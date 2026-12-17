"""Opt-in exact-math fast paths for the Wave 5 trainer."""
from __future__ import annotations

import math
from collections import defaultdict
from contextlib import contextmanager
from statistics import fmean

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FAST_HARD_UNCHUNKED_ELEMENTS = 64_000_000
FAST_FROZEN_CHUNK_ELEMENTS = 1 << 25
HEAD_FLIP_BUCKETS = ((0, 1000, "0_1k"), (1000, 10000, "1k_10k"),
                     (10000, 50000, "10k_50k"), (50000, 100000, "50k_100k"),
                     (100000, None, "100k_end"))


@torch.no_grad()
def unfreeze_tied_vocab_from_teacher(student, teacher, *, lab, quarot: bool, lat_clip: float):
    """Initialize trainable latent magnitudes while retaining the saved binary weights."""
    module = student.lm_head
    assert module is student.model.embed_tokens and isinstance(module, lab.Q10TiedVocab)
    assert module.mode == "ctrl_zeroflip" and not hasattr(module, "w_lat")
    signs = module._buffers["signs"]
    if not math.isfinite(lat_clip) or lat_clip <= 0.0:
        raise ValueError("Vocabulary latent clipping requires a finite positive lat_clip")
    if quarot:
        from src.quarot_q10 import fwht

    embedding = teacher.model.embed_tokens.weight[:module.out_features].detach()
    assert embedding.shape == (module.out_features, module.in_features)
    latent = torch.empty(signs.shape, dtype=torch.float32, device=module.s0.device)
    for rows in lab._row_slices(embedding.shape, max_elements=FAST_FROZEN_CHUNK_ELEMENTS):
        emb_w = embedding[rows].to(dtype=torch.float32, copy=True)
        if quarot:
            emb_w = fwht(emb_w)
        groups = emb_w.unflatten(1, (-1, lab.GROUP_SIZE)).abs_()
        s0_init = groups.mean(-1, keepdim=True).clamp_min_(1e-6)
        mag = groups.div_(s0_init).clamp_(min(1e-6, lat_clip), lat_clip)
        positive = signs[rows].to(embedding.device) >= 0
        latent[rows].copy_(mag * torch.where(positive, 1.0, -1.0))
        assert bool(((latent[rows] >= 0) == positive.to(latent.device)).all())

    del module._buffers["signs"]
    module.w_lat = torch.nn.Parameter(latent)
    module.mode = "hard_ste"
    module.lat_clip = float(lat_clip)


@torch.no_grad()
def clamp_body_scales_(student, lab, *, scale_min: float = 0.0, scale_max: float = 0.0) -> int:
    """Clamp body log-scales to feasible bounds without changing their base scales."""
    if (not math.isfinite(scale_min) or not math.isfinite(scale_max)
            or scale_min < 0.0 or scale_max < 0.0):
        raise ValueError("Body scale bounds must be finite and nonnegative")
    if scale_min > 0.0 and scale_max > 0.0 and scale_min > scale_max:
        raise ValueError("body scale minimum cannot exceed body scale maximum")
    stats = dict(n_clamped_hi=0, n_clamped_lo=0, n_s0_exceeds_max=0)
    clamp_body_scales_.last_stats = stats
    if scale_min == 0.0 and scale_max == 0.0:
        return 0

    total_clamped = 0
    for module in lab.quantized_modules(student):
        if isinstance(module, lab.Q10TiedVocab):
            continue
        s0 = module.s0.detach().float().clamp_min(1e-12)
        phi = module.phi.data
        phi_float = phi.float()
        if scale_max > 0.0:
            hi = math.log(scale_max) - s0.log()
            effective_hi = hi.clamp(-4.0, 4.0)
            stats["n_s0_exceeds_max"] += int((s0 * math.exp(-4.0) > scale_max).sum())
        else:
            effective_hi = torch.full_like(s0, 4.0)
        above = phi_float > effective_hi
        if bool(above.any()):
            phi[above] = effective_hi[above].to(phi.dtype)
            count = int(above.sum())
            stats["n_clamped_hi"] += count
            total_clamped += count

        if scale_min > 0.0:
            lo = math.log(scale_min) - s0.log()
            effective_lo = lo.clamp(-4.0, 4.0)
        else:
            effective_lo = torch.full_like(s0, -4.0)
        below = phi.float() < effective_lo
        if bool(below.any()):
            phi[below] = effective_lo[below].to(phi.dtype)
            count = int(below.sum())
            stats["n_clamped_lo"] += count
            total_clamped += count

    return total_clamped


clamp_body_scales_.last_stats = dict(n_clamped_hi=0, n_clamped_lo=0, n_s0_exceeds_max=0)


class QuaRotMobilityTracker:
    """Measure latent mobility against a compact CPU reference."""

    def __init__(self, teacher_path, lab, *, apply_quarot=True, rotate_vocab: bool | None = None,
                 student_paths=None):
        from transformers import Qwen3ForCausalLM

        with torch.device("cpu"):
            ref_model = Qwen3ForCausalLM.from_pretrained(
                teacher_path, dtype=torch.bfloat16, local_files_only=True,
            )
        rotate_vocab = apply_quarot if rotate_vocab is None else bool(rotate_vocab)
        unrotated_head = None
        if apply_quarot:
            if not rotate_vocab:
                unrotated_head = ref_model.lm_head.weight.detach().cpu().clone()
            lab.apply_quarot_r1(ref_model, inplace=True, wrap_final_norm=False,
                                include_v_o_head_hadamard=True)
        self._init_from_model(ref_model, lab, student_paths)
        if unrotated_head is not None and "lm_head" in self.ref_signs:
            self.ref_signs["lm_head"] = unrotated_head >= 0
            if "lm_head" in self.probes:
                self.ref_weights["lm_head"] = unrotated_head
        del ref_model

    @classmethod
    def from_model(cls, ref_model, lab, *, student_paths=None):
        tracker = cls.__new__(cls)
        tracker._init_from_model(ref_model, lab, student_paths)
        return tracker

    @torch.no_grad()
    def _init_from_model(self, ref_model, lab, student_paths):
        paths = list(lab.body_paths(ref_model))
        if getattr(ref_model, "lm_head", None) is not None:
            paths.append("lm_head")
        if student_paths is not None:
            selected = set(student_paths)
            paths = [path for path in paths if path in selected]
        probes = lab.magnitude_probes(ref_model)
        self.probes = {}
        self.ref_signs = {}
        self.ref_weights = {}
        for path in paths:
            weight = ref_model.get_submodule(path).weight.detach().cpu()
            self.ref_signs[path] = weight >= 0
            if path in probes:
                self.probes[path] = probes[path].detach().cpu()
                self.ref_weights[path] = weight.to(dtype=torch.bfloat16, copy=True)

    @torch.no_grad()
    def measure(self, student, lab):
        num_layers = student.config.num_hidden_layers
        layer_flips = [0] * num_layers
        layer_weights = [0] * num_layers
        head_flips = head_weights = head_rows_flipped = 0
        head_bucket_fractions = None
        deciles = torch.zeros(2, 10, dtype=torch.long, device="cpu")
        probe_stats = []
        projection_fractions = defaultdict(list)
        samples = []

        for path, ref_signs in self.ref_signs.items():
            is_head = path == "lm_head"
            if is_head and not isinstance(getattr(student, "lm_head", None), lab.Q10TiedVocab):
                continue
            module = student.get_submodule(path)
            width = module.in_features
            labels = self.probes.get(path)
            flips = 0
            if is_head:
                buckets = [(lo, min(hi or module.out_features, module.out_features), label)
                           for lo, hi, label in HEAD_FLIP_BUCKETS if lo < module.out_features]
                head_bucket_flips = dict.fromkeys((label for _, _, label in buckets), 0)
            if labels is not None:
                if module.mode == "hard_ste" and module.s0.is_cuda:
                    # Use Q10Linear's hard-STE scale formula with CPU inputs.
                    phi = module.phi.detach().cpu()
                    scales = module.s0.cpu() * phi.clamp(-4.0, 4.0).exp()
                    if module._fixed_analytical_scale is not None:
                        scales.mul_(module._fixed_analytical_scale.cpu())
                else:
                    scales = module.scales().detach().cpu()
                hard_scales = scales.half().float()
                ref_weight = self.ref_weights[path]
                dot = pred_sq = ref_sq = 0.0

            for rows, source in module._source_chunks():
                groups = source.detach().cpu()
                signs = groups.flatten(1) >= 0
                changed = signs != ref_signs[rows, :width]
                if is_head:
                    row_flips = changed.sum(dim=1)
                    flips += int(row_flips.sum())
                    head_rows_flipped += int((row_flips > 0).sum())
                    for lo, hi, label in buckets:
                        start, stop = max(lo, rows.start), min(hi, rows.stop)
                        if start < stop:
                            head_bucket_flips[label] += int(
                                row_flips[start - rows.start:stop - rows.start].sum())
                else:
                    flips += int(changed.sum())
                    # Continue the projection's stride across chunk boundaries.
                    start = (-rows.start * width) % 256
                    samples.append(groups.reshape(-1)[start::256].abs().float())
                if labels is not None:
                    start, end = rows.start * width, rows.stop * width
                    deciles += lab._decile_counts(changed, labels[start:end])
                    hard_weight = hard_scales[rows, :, None] * lab.sign_nz(groups, dtype=torch.int8)
                    reference = ref_weight[rows, :width].float().reshape_as(groups)
                    dot += float((hard_weight * reference).sum(dtype=torch.float64))
                    pred_sq += float(hard_weight.square_().sum(dtype=torch.float64))
                    ref_sq += float(reference.square_().sum(dtype=torch.float64))
                    del hard_weight, reference
                del groups, source, signs, changed

            if labels is not None and ref_sq:
                probe_stats.append((math.sqrt(pred_sq / ref_sq), dot / ref_sq))
            count = module.out_features * width
            if is_head:
                head_flips, head_weights = flips, count
                head_bucket_fractions = {label: head_bucket_flips[label] / ((hi - lo) * width)
                                         for lo, hi, label in buckets}
            else:
                layer = int(path.split(".")[2])
                layer_flips[layer] += flips
                layer_weights[layer] += count
                projection_fractions[path.rsplit(".", 1)[-1]].append(flips / count)

        thirds = [[], [], []]
        for layer, count in enumerate(layer_weights):
            if count:
                thirds[3 * layer // num_layers].append(layer_flips[layer] / count)
        body_flips, body_weights = sum(layer_flips), sum(layer_weights)
        rho, alpha = lab._mean_frobenius(probe_stats)
        quantiles = {}
        if samples:
            sample = torch.cat(samples)
            probabilities = sample.new_tensor([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
            quantiles.update(zip(("p01", "p05", "p10", "p25", "p50", "p75", "p90"),
                                 torch.quantile(sample, probabilities).tolist(), strict=True))
            quantiles.update(frac_lt_005=int((sample < 0.05).sum()) / sample.numel(),
                             frac_lt_010=int((sample < 0.10).sum()) / sample.numel(),
                             frac_lt_025=int((sample < 0.25).sum()) / sample.numel())
        return dict(body_flip_frac=body_flips / body_weights if body_weights else None,
                    head_flip_frac=head_flips / head_weights if head_weights else None,
                    head_rows_flipped=head_rows_flipped if head_weights else None,
                    head_flip_frac_buckets=head_bucket_fractions,
                    flip_frac_total=(body_flips + head_flips) / (body_weights + head_weights)
                    if body_weights + head_weights else None,
                    **lab._decile_report(deciles),
                    layer_flip_thirds=[fmean(third) if third else None for third in thirds],
                    probe_mean_rho_F=rho, probe_mean_alpha_F=alpha,
                    proj_flip_frac={name: fmean(values) for name, values in projection_fractions.items()},
                    w_lat_quantiles=quantiles)


class FusedProjectedKL(torch.autograd.Function):
    """Compute projected teacher KL and its two student gradients in one pass."""

    @staticmethod
    def forward(ctx, hidden, weight, teacher_hidden, teacher_weight, sequences,
                chunk_positions=512, temperature=1.0):
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("Teacher temperature must be finite and positive")
        if sequences <= 0 or chunk_positions <= 0:
            raise ValueError("sequences and chunk_positions must be positive")
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        grad_weight_fp32 = (torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
                            if need_weight else None)
        kl = torch.zeros((), dtype=torch.float32, device=hidden.device)
        unit_gain = float(temperature) / sequences
        for start in range(0, len(hidden), chunk_positions):
            rows = slice(start, start + chunk_positions)
            s = F.linear(hidden[rows], weight).float().div_(temperature)
            log_q = s.log_softmax(-1)
            p = F.linear(teacher_hidden[rows], teacher_weight).float().div_(temperature).softmax(-1)
            kl.add_(F.kl_div(log_q, p, reduction="sum") * (temperature ** 2))
            mass = p.mul_(unit_gain).sum(-1, keepdim=True)
            grad_logits = log_q.exp_().mul_(mass).sub_(p).to(hidden.dtype)
            if grad_hidden is not None:
                grad_hidden[rows] = grad_logits @ weight
            if grad_weight_fp32 is not None:
                grad_weight_fp32.add_(torch.mm(grad_logits.T, hidden[rows]))
        grad_weight = grad_weight_fp32.to(weight.dtype) if grad_weight_fp32 is not None else None
        del grad_weight_fp32
        ctx.save_for_backward(grad_hidden, grad_weight)
        return kl / sequences

    @staticmethod
    def backward(ctx, grad_kl):
        grad_hidden, grad_weight = ctx.saved_tensors
        return (grad_hidden * grad_kl if grad_hidden is not None else None,
                grad_weight * grad_kl if grad_weight is not None else None,
                None, None, None, None, None)


class FastHardEffectiveWeight(torch.autograd.Function):
    """Unchunked hard STE for the dense, uncapped Wave 5 projections."""

    @staticmethod
    def forward(ctx, source, scales, latent_scales, module, dtype, fp16_scale_ste=False,
                soft_fwd_t=0.0):
        mask = _soft_or_hard_mask(source, soft_fwd_t)
        fwd_scales = scales.to(torch.float16).to(scales.dtype) if fp16_scale_ste else scales
        weight = (fwd_scales.unsqueeze(-1) * mask).to(dtype).flatten(1)
        local_scales = scales if latent_scales is None else latent_scales
        ctx.save_for_backward(source, local_scales)
        ctx.module = module
        ctx.soft_fwd_t = float(soft_fwd_t)
        ctx.scale_power = float(getattr(module, "_ste_scale_power", 1.0))
        ctx.set_materialize_grads(False)
        return weight

    @staticmethod
    def backward(ctx, grad_weight):
        source, local_scales = ctx.saved_tensors
        grad_source = grad_scale = None
        if grad_weight is not None:
            mask = _soft_or_hard_mask(source, ctx.soft_fwd_t)
            grad = grad_weight.reshape(source.shape).float()
            grad_scale = (grad * mask).sum(-1)
            if ctx.needs_input_grad[0]:
                if ctx.scale_power == 1.0:
                    grad_source = grad * local_scales.unsqueeze(-1)
                elif ctx.scale_power == 0.0:
                    grad_source = grad.clone()
                else:
                    grad_source = grad * local_scales.clamp_min(1e-12).pow(
                        ctx.scale_power,
                    ).unsqueeze(-1)
                grad_source.mul_(source.abs() <= ctx.module.lat_clip)
        return (grad_source, grad_scale, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def _soft_or_hard_mask(source, soft_fwd_t):
    if soft_fwd_t <= 0.0:
        return torch.where(source >= 0, 1.0, -1.0)
    mask = torch.tanh(source.float() * soft_fwd_t)
    rms = mask.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return mask / rms


class FastFrozenHardEffectiveWeight(torch.autograd.Function):
    """Chunked tied-vocabulary STE with fixed signs and trainable row scales."""

    @staticmethod
    def forward(ctx, source, scales, dtype, fp16_scale_ste=False):
        output = torch.empty(source.shape, dtype=dtype, device=source.device)
        flat_source = source.reshape(-1)
        flat_output = output.reshape(-1)
        fwd_scales = scales.to(torch.float16).to(scales.dtype) if fp16_scale_ste else scales
        expanded_scales = fwd_scales.unsqueeze(-1).expand_as(source).reshape(-1)
        chunk = FAST_FROZEN_CHUNK_ELEMENTS
        for start in range(0, source.numel(), chunk):
            stop = min(start + chunk, source.numel())
            signs = torch.where(flat_source[start:stop] >= 0, 1.0, -1.0)
            flat_output[start:stop] = (expanded_scales[start:stop] * signs).to(dtype)
        ctx.save_for_backward(source, scales)
        ctx.set_materialize_grads(False)
        return output.flatten(1)

    @staticmethod
    def backward(ctx, grad_weight):
        source, scales = ctx.saved_tensors
        if grad_weight is None:
            if len(ctx.needs_input_grad) == 4:
                return None, None, None, None
            return None, None, None
        grad_scale = torch.zeros_like(scales)
        flat_source = source.reshape(-1)
        flat_grad = grad_weight.reshape(-1)
        group_size = source.shape[-1]
        chunk = FAST_FROZEN_CHUNK_ELEMENTS
        grad_flat = grad_scale.reshape(-1)
        for start in range(0, source.numel(), chunk):
            stop = min(start + chunk, source.numel())
            signs = torch.where(flat_source[start:stop] >= 0, 1.0, -1.0)
            first_group = start // group_size
            grad_flat[first_group:first_group + (stop - start) // group_size] = (
                flat_grad[start:stop].float().mul_(signs).view(-1, group_size).sum(-1))
        if len(ctx.needs_input_grad) == 4:
            return None, grad_scale, None, None
        return None, grad_scale, None


class FastChunkedHardEffectiveWeight(torch.autograd.Function):
    """Hard STE with trainable signs and whole groups in each chunk."""

    @staticmethod
    def forward(ctx, source, scales, dtype, lat_clip, fp16_scale_ste=False):
        output = torch.empty(source.shape, dtype=dtype, device=source.device)
        group_size = source.shape[-1]
        chunk = max(group_size, (FAST_FROZEN_CHUNK_ELEMENTS // group_size) * group_size)
        flat_source = source.reshape(-1)
        flat_output = output.view(-1)
        fwd_scales = scales.to(torch.float16).to(scales.dtype) if fp16_scale_ste else scales
        flat_scales = fwd_scales.reshape(-1)
        for start in range(0, source.numel(), chunk):
            stop = min(start + chunk, source.numel())
            groups = slice(start // group_size, stop // group_size)
            signs = torch.where(flat_source[start:stop] >= 0, 1.0, -1.0).view(-1, group_size)
            flat_output[start:stop] = (flat_scales[groups, None] * signs).view(-1).to(dtype)
        ctx.save_for_backward(source, scales)
        ctx.lat_clip = float(lat_clip)
        ctx.set_materialize_grads(False)
        return output.flatten(1)

    @staticmethod
    def backward(ctx, grad_weight):
        if grad_weight is None:
            return (None,) * len(ctx.needs_input_grad)
        source, scales = ctx.saved_tensors
        group_size = source.shape[-1]
        chunk = max(group_size, (FAST_FROZEN_CHUNK_ELEMENTS // group_size) * group_size)
        flat_source = source.reshape(-1)
        flat_grad = grad_weight.reshape(-1)
        flat_scales = scales.reshape(-1)
        grad_scale = torch.zeros_like(scales, memory_format=torch.contiguous_format)
        grad_flat = grad_scale.view(-1)
        grad_source = None
        if ctx.needs_input_grad[0]:
            grad_source = torch.empty_like(source, memory_format=torch.contiguous_format)
            grad_source_flat = grad_source.view(-1)
        for start in range(0, source.numel(), chunk):
            stop = min(start + chunk, source.numel())
            groups = slice(start // group_size, stop // group_size)
            src_chunk = flat_source[start:stop].view(-1, group_size)
            signs = torch.where(src_chunk >= 0, 1.0, -1.0)
            g_chunk = flat_grad[start:stop].float().view(-1, group_size)
            grad_flat[groups] = (g_chunk * signs).sum(-1)
            if grad_source is not None:
                gs = g_chunk * flat_scales[groups, None]
                gs.mul_(src_chunk.abs() <= ctx.lat_clip)
                grad_source_flat[start:stop].copy_(gs.view(-1))
        return (grad_source, grad_scale, None, None, None)[:len(ctx.needs_input_grad)]


class _EffectiveWeightDispatch:
    """Preserve the reference Function for every unsupported mode."""

    original = None
    fp16_scale_ste = False
    soft_fwd_t = 0.0

    @staticmethod
    def generator(*args, **kwargs):
        return _EffectiveWeightDispatch.original.generator(*args, **kwargs)

    @staticmethod
    def values(*args, **kwargs):
        return _EffectiveWeightDispatch.original.values(*args, **kwargs)

    @classmethod
    def apply(cls, source, scales, analytical, latent_scales, module, dtype, kind, seed,
              compute_aux, capture_grad, group_normalizer, *lowrank):
        fixed_signs = kind == "signs" and not source.requires_grad
        eligible = ((kind == "hard" or fixed_signs) and not lowrank and not compute_aux and not capture_grad
                    and analytical is None and group_normalizer is None
                    and module.hard_margin_cap == 0.0)
        if eligible:
            if source.numel() <= FAST_HARD_UNCHUNKED_ELEMENTS:
                if kind == "hard" and cls.soft_fwd_t > 0.0:
                    return FastHardEffectiveWeight.apply(source, scales, latent_scales, module, dtype,
                                                         cls.fp16_scale_ste, cls.soft_fwd_t), scales.new_zeros(())
                if cls.fp16_scale_ste:
                    return FastHardEffectiveWeight.apply(source, scales, latent_scales, module, dtype, True), scales.new_zeros(())
                return FastHardEffectiveWeight.apply(source, scales, latent_scales, module, dtype), scales.new_zeros(())
            if source.requires_grad:
                if kind == "hard" and cls.soft_fwd_t == 0.0 and latent_scales is None:
                    return FastChunkedHardEffectiveWeight.apply(
                        source, scales, dtype, module.lat_clip, cls.fp16_scale_ste), scales.new_zeros(())
                return cls.original.apply(source, scales, analytical, latent_scales, module, dtype, kind,
                                          seed, compute_aux, capture_grad, group_normalizer, *lowrank)
            if cls.fp16_scale_ste:
                return FastFrozenHardEffectiveWeight.apply(source, scales, dtype, True), scales.new_zeros(())
            return FastFrozenHardEffectiveWeight.apply(source, scales, dtype), scales.new_zeros(())
        return cls.original.apply(source, scales, analytical, latent_scales, module, dtype, kind, seed,
                                  compute_aux, capture_grad, group_normalizer, *lowrank)


@contextmanager
def install_fast_ops(lab, *, fused_kl=False, fast_hard_ste=False, fp16_scale_ste=False,
                     soft_fwd_t: float = 0.0):
    """Install opt-in training hooks, scoped so eval retains reference behavior."""
    from unittest.mock import patch

    if not math.isfinite(soft_fwd_t) or soft_fwd_t < 0.0:
        raise ValueError("soft_fwd_t must be finite and nonnegative")
    original_kl = lab._ProjectedKL

    class ProjectedKLDispatch:
        @staticmethod
        def apply(*args):
            if fused_kl:
                return FusedProjectedKL.apply(*args)
            return original_kl.apply(*args)

    with patch.object(lab, "_ProjectedKL", ProjectedKLDispatch):
        if fast_hard_ste:
            dispatch = _EffectiveWeightDispatch
            previous_original = dispatch.original
            previous_fp16_scale_ste = dispatch.fp16_scale_ste
            previous_soft_fwd_t = dispatch.soft_fwd_t
            if lab._EffectiveWeight is not dispatch:
                dispatch.original = lab._EffectiveWeight
            dispatch.fp16_scale_ste = fp16_scale_ste
            dispatch.soft_fwd_t = soft_fwd_t
            try:
                with patch.object(lab, "_EffectiveWeight", dispatch):
                    yield
            finally:
                dispatch.original = previous_original
                dispatch.fp16_scale_ste = previous_fp16_scale_ste
                dispatch.soft_fwd_t = previous_soft_fwd_t
        else:
            yield


def enable_selective_checkpointing(student, ckpt_layers):
    layers = student.model.layers
    if not 0 <= ckpt_layers <= len(layers):
        raise ValueError(f"ckpt_layers must be between 0 and {len(layers)}")
    if ckpt_layers == 0:
        return
    if ckpt_layers == len(layers):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return
    if ckpt_layers == 1:
        indices = [len(layers) // 2]
    else:
        indices = sorted({round(i * (len(layers) - 1) / (ckpt_layers - 1))
                          for i in range(ckpt_layers)})
    for index in indices:
        layer = layers[index]
        original = layer.forward

        def wrapped(*args, _original=original, _layer=layer, **kwargs):
            if not _layer.training or not torch.is_grad_enabled():
                return _original(*args, **kwargs)
            return checkpoint(lambda *values: _original(*values, **kwargs), *args, use_reentrant=False)

        layer.forward = wrapped


def _muon_groups(optimizer, *, include_without_grad=False):
    groups = defaultdict(list)
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param in optimizer.spectral_params and (include_without_grad or param.grad is not None):
                name = optimizer.spectral_params[param]
                layer = int(name.split(".")[2])
                out_features = param.size(0)
                in_features = param.numel() // out_features
                tall = out_features > in_features
                shape = (in_features, out_features) if tall else (out_features, in_features)
                key = (*shape, tall, group["lr"], group["weight_decay"], group["betas"][0])
                groups[key].append(param)
    return groups


@torch.no_grad()
def compute_muon_servo_scale(optimizer, target_p05, *, stride=256, min_scale=0.25, max_scale=2.0,
                             rank=0, world_size=1, device=None) -> float:
    """Sample body latent margins on rank zero and share the resulting Muon scale."""
    if target_p05 <= 0.0:
        return 1.0
    scale = 1.0
    if rank == 0:
        groups = _muon_groups(optimizer, include_without_grad=True)
        samples = [param.detach().reshape(-1)[::stride].abs().float()
                   for params in groups.values() for param in params]
        if samples:
            p05 = float(torch.quantile(torch.cat(samples), 0.05))
            scale = max(min_scale, min(max_scale, p05 / target_p05))
    if world_size > 1:
        if device is None:
            device = next((param.device for group in optimizer.param_groups for param in group["params"]), None)
        shared_scale = torch.tensor([scale], dtype=torch.float64, device=device)
        dist.broadcast(shared_scale, src=0)
        scale = shared_scale.item()
    return scale


def _ema_var_factor(beta: float, step: int) -> float:
    if beta <= 0.0 or step <= 1:
        return 1.0
    b_k = beta ** step
    return ((1.0 - beta) / (1.0 + beta)) * ((1.0 + b_k) / (1.0 - b_k))


def _tikhonov_sigma_mp(state, gradient, *, beta, momentum_mode, rows, cols):
    """Update the gradient noise estimate and return the lookahead's MP edge."""
    step = state["step"]
    if step == 1:
        return 0.0
    prev_exp = state["exp_avg"].float()
    if prev_exp is state["exp_avg"]:
        # A FP32 buffer still holds the previous momentum for lerp_.
        prev_exp = prev_exp.clone()
    if beta > 0.0:
        prev_exp.div_(1.0 - beta ** (step - 1))
    diff_sq = float(prev_exp.sub_(gradient).square_().sum().item())
    v_inst = diff_sq / (1.0 + _ema_var_factor(beta, step - 1))
    alpha_v = 0.05
    v_ema = (1.0 - alpha_v) * float(state.get("v_ema", 0.0)) + alpha_v * v_inst
    state["v_ema"] = v_ema
    v_hat = v_ema / (1.0 - (1.0 - alpha_v) ** (step - 1))

    c_t = _ema_var_factor(beta, step)
    c_eff = c_t
    if momentum_mode == "nesterov_lerp" and beta > 0.0:
        w0 = (1.0 - beta) / (1.0 - beta ** step)
        c_eff = ((1.0 - beta) + beta * w0) ** 2 + beta ** 2 * max(0.0, c_t - w0 * w0)
    return math.sqrt(max(0.0, c_eff * v_hat)) * (1.0 / math.sqrt(rows) + 1.0 / math.sqrt(cols))


@torch.no_grad()
def fast_muon_step_all(optimizer, rank=0, world_size=1, shard_muon=False, batch_size=16,
                       equal_aspect=False, *, hysteretic_sign_gate=False, commit_margin=0.0,
                       circuit_aspect=False, servo_scale=1.0, ns_steps=5,
                       momentum_mode="legacy_add", beta1=None, bias_correct=False, fp32_state=False,
                       tail_layers: int = 0, tail_mult: float = 1.0,
                       tikhonov_c: float = 0.0, tikhonov_warmup: int = 10):
    """Apply Muon momentum and the Newton-Schulz polynomial in batched GEMMs."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if ns_steps < 1:
        raise ValueError("ns_steps must be positive")
    if not math.isfinite(commit_margin) or commit_margin < 0.0:
        raise ValueError("commit_margin must be finite and nonnegative")
    if momentum_mode not in ("legacy_add", "nesterov_lerp", "ema", "nyquist_notch"):
        raise ValueError("momentum_mode must be legacy_add, nesterov_lerp, ema, or nyquist_notch")
    if momentum_mode == "nyquist_notch" and beta1 is not None:
        raise ValueError("--muon-beta1 is unused with nyquist_notch")
    if beta1 is not None and (not math.isfinite(beta1) or not 0.0 <= beta1 < 1.0):
        raise ValueError("beta1 must be finite and in [0.0, 1.0)")
    if momentum_mode in ("legacy_add", "nyquist_notch") and bias_correct:
        raise ValueError("--muon-bias-correct requires nesterov_lerp or ema")
    if type(tail_layers) is not int or tail_layers < 0:
        raise ValueError("tail_layers must be a nonnegative int")
    if not isinstance(tail_mult, (int, float)) or not math.isfinite(tail_mult) or tail_mult <= 0.0:
        raise ValueError("tail_mult must be finite and positive")
    if (not isinstance(tikhonov_c, (int, float)) or isinstance(tikhonov_c, bool)
            or not math.isfinite(tikhonov_c) or tikhonov_c < 0.0):
        raise ValueError("tikhonov_c must be finite and nonnegative")
    if type(tikhonov_warmup) is not int or tikhonov_warmup < 1:
        raise ValueError("tikhonov_warmup must be a positive int")
    tikhonov = tikhonov_c > 0.0
    if tikhonov:
        if momentum_mode not in ("ema", "nesterov_lerp") or bias_correct is not True:
            raise ValueError("tikhonov_c > 0 requires ema or nesterov_lerp with bias_correct=True")
        optimizer._tikhonov_last = {}
    num_layers = getattr(optimizer, "num_layers", None)
    if num_layers is None:
        if tail_layers > 0:
            raise ValueError("tail_layers > 0 requires optimizer.num_layers to be set")
        depth_split = 14
    else:
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("optimizer.num_layers must be a positive int")
        depth_split = num_layers // 2
    tail_start = num_layers - tail_layers if tail_layers else None
    # Rounding a previous FP32 gradient to BF16 can turn exact cancellation into a nonzero update.
    fp32_state = fp32_state or momentum_mode == "nyquist_notch"
    groups = _muon_groups(optimizer, include_without_grad=True)
    for key, params in groups.items():
        rows, cols, tall, lr, weight_decay, beta = key
        eff_beta = beta if beta1 is None else beta1
        ordered = sorted(params, key=lambda param: optimizer.spectral_params[param])
        owners = {param: index % world_size for index, param in enumerate(ordered)}
        active = [param for param in ordered if param.grad is not None
                  and (not shard_muon or world_size == 1 or owners[param] == rank)]
        aug_cols = cols + rows if tikhonov else cols
        matrix_elements = rows * aug_cols
        gram_elements = rows * rows
        bytes_per_item = 2 * (matrix_elements + gram_elements) * torch.empty((), dtype=torch.bfloat16).element_size()
        scratch_batch = max(1, min(batch_size, (480 * 1024 * 1024) // bytes_per_item))
        for start in range(0, len(active), scratch_batch):
            batch = active[start:start + scratch_batch]
            augmented = False
            if tikhonov:
                direction = None
                lams, sigma_mps, m_fros = [], [], []
            else:
                matrix = torch.empty((len(batch), rows, cols), dtype=torch.bfloat16,
                                     device=batch[0].device)
            layers = []
            for index, param in enumerate(batch):
                state = optimizer.state[param]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32 if fp32_state else torch.bfloat16)
                elif fp32_state and state["exp_avg"].dtype != torch.float32:
                    state["exp_avg"] = state["exp_avg"].to(dtype=torch.float32)
                state["step"] = state.get("step", 0) + 1
                gradient = param.grad.float()
                if tikhonov:
                    sigma_mp = _tikhonov_sigma_mp(state, gradient, beta=eff_beta, momentum_mode=momentum_mode,
                                                  rows=rows, cols=cols)
                    lam = tikhonov_c * sigma_mp if state["step"] > tikhonov_warmup and sigma_mp > 0.0 else 0.0
                if momentum_mode == "nyquist_notch":
                    prev = state["exp_avg"].float()
                    if state["step"] == 1:
                        lookahead = gradient.flatten(1)
                    else:
                        lookahead = gradient.add(prev).mul_(0.5).flatten(1)
                    state["exp_avg"].copy_(gradient)
                    matrix[index].copy_(lookahead.T if tall else lookahead)
                    layers.append(int(optimizer.spectral_params[param].split(".")[2]))
                    del gradient, prev, lookahead
                    continue
                momentum = state["exp_avg"].float().lerp_(gradient, 1 - eff_beta)
                state["exp_avg"].copy_(momentum)
                if bias_correct and eff_beta > 0.0:
                    m_view = momentum / (1.0 - eff_beta ** state["step"])
                else:
                    m_view = momentum
                if momentum_mode == "legacy_add":
                    if hysteretic_sign_gate:
                        # FP32 gradients can alias param.grad, which the gate still needs.
                        lookahead = gradient.add(momentum, alpha=eff_beta).flatten(1)
                    else:
                        lookahead = gradient.add_(momentum, alpha=eff_beta).flatten(1)
                elif momentum_mode == "nesterov_lerp":
                    if hysteretic_sign_gate:
                        lookahead = gradient.lerp(m_view, eff_beta).flatten(1)
                    else:
                        lookahead = gradient.lerp_(m_view, eff_beta).flatten(1)
                else:
                    lookahead = m_view.flatten(1)
                if tikhonov:
                    m_fro = float(torch.linalg.vector_norm(lookahead, dtype=torch.float32).item())
                    if lam > 0.0 and not augmented:
                        # The earlier matrices have lambda=0 and are already normalized.
                        padded = torch.zeros((len(batch), rows, aug_cols), dtype=torch.bfloat16,
                                             device=batch[0].device)
                        if direction is not None:
                            padded[:index, :, :cols].copy_(direction[:index])
                        direction = padded
                        del padded
                        augmented = True
                    elif direction is None:
                        direction = torch.empty((len(batch), rows, cols), dtype=torch.bfloat16,
                                                device=batch[0].device)
                    norm_a = math.sqrt(m_fro ** 2 + rows * (lam ** 2)) if lam > 0.0 else m_fro
                    norm_a = max(norm_a, 1e-30)
                    direction[index, :, :cols].copy_((lookahead.T if tall else lookahead) / norm_a)
                    if lam > 0.0:
                        direction[index, :, cols:].diagonal().fill_(lam / norm_a)
                    lams.append(lam)
                    sigma_mps.append(sigma_mp)
                    m_fros.append(m_fro)
                    del m_view
                else:
                    matrix[index].copy_(lookahead.T if tall else lookahead)
                layers.append(int(optimizer.spectral_params[param].split(".")[2]))
                del gradient, momentum, lookahead
            if not tikhonov:
                norm = torch.linalg.vector_norm(matrix, dtype=torch.float32, dim=(1, 2)).clamp_min_(1e-30)
                direction = (matrix.float() / norm[:, None, None]).to(torch.bfloat16)
            for _ in range(ns_steps):
                gram = torch.bmm(direction, direction.transpose(1, 2))
                polynomial = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
                del gram
                direction = torch.baddbmm(direction, polynomial, direction, beta=3.4445)
                del polynomial
            # Include the regularization block so RMS scaling retains the damping.
            full_norm = torch.linalg.vector_norm(direction, dtype=torch.float32, dim=(1, 2))
            rms = full_norm / math.sqrt(rows * cols)
            if tikhonov:
                if augmented:
                    slice_norm = torch.linalg.vector_norm(direction[:, :, :cols], dtype=torch.float32, dim=(1, 2))
                    d_eff_frac = (slice_norm.square() / full_norm.square().clamp_min(1e-30)).tolist()
                else:
                    d_eff_frac = [1.0] * len(batch)
                for index, param in enumerate(batch):
                    name = optimizer.spectral_params[param]
                    optimizer._tikhonov_last[name] = dict(
                        d_eff_frac=float(d_eff_frac[index]), lam=float(lams[index]),
                        sigma_mp=float(sigma_mps[index]), m_fro=float(m_fros[index]), rows=rows, cols=cols,
                    )
            target = torch.tensor([
                lr * optimizer.muon_rms_scale
                * (1.0 if equal_aspect else math.sqrt(max(
                    1.0, param.size(0) / (param.numel() // param.size(0)))))
                * (tail_mult if tail_start is not None and layer >= tail_start
                   else optimizer.muon_depth_mult if layer >= depth_split else 1.0)
                for param, layer in zip(batch, layers, strict=True)
            ], dtype=torch.float32, device=direction.device)
            if circuit_aspect:
                residual_writers = (".v_proj", ".o_proj", ".down_proj")
                target.mul_(target.new_tensor([
                    0.85 if optimizer.spectral_params[param].endswith(residual_writers) else 1.0
                    for param in batch
                ]))
            if servo_scale != 1.0:
                target.mul_(servo_scale)
            scales = target / rms.clamp_min_(1e-30)
            for index, param in enumerate(batch):
                if augmented:
                    update = direction[index, :, :cols].T if tall else direction[index, :, :cols]
                else:
                    update = direction[index].T if tall else direction[index]
                if not hysteretic_sign_gate and commit_margin <= 0.0:
                    if weight_decay:
                        param.mul_(1 - lr * weight_decay)
                    param.sub_(update.reshape_as(param).float().mul_(scales[index]))
                    continue
                delta = update.reshape_as(param).float().mul_(scales[index])
                prev_pos = param >= 0
                candidate = (param * (1 - lr * weight_decay) if weight_decay else param) - delta
                cand_pos = candidate >= 0
                crossing = prev_pos != cand_pos
                accepted = crossing
                if hysteretic_sign_gate:
                    grad, exp_avg = param.grad, optimizer.state[param]["exp_avg"]
                    coherent = torch.where(prev_pos, (grad > 0) & (exp_avg > 0), (grad < 0) & (exp_avg < 0))
                    held = torch.where(prev_pos, candidate.new_full((), 1e-4), candidate.new_full((), -1e-4))
                    candidate = torch.where(crossing & ~coherent, held, candidate)
                    accepted = crossing & coherent
                if commit_margin > 0.0:
                    committed = torch.where(cand_pos, candidate.clamp_min(commit_margin),
                                            candidate.clamp_max(-commit_margin))
                    candidate = torch.where(accepted, committed, candidate)
                param.copy_(candidate)
            if tikhonov:
                del update, direction
    if shard_muon and world_size > 1:
        broadcast_sharded_muon_parameters(optimizer, rank, world_size)


@torch.no_grad()
def broadcast_sharded_muon_parameters(optimizer, rank, world_size):
    """Broadcast owner updates in asynchronous, bounded flat buckets."""
    groups = _muon_groups(optimizer, include_without_grad=True)
    pending = []

    def finish_pending():
        nonlocal pending
        for buffer, handle, destinations in pending:
            handle.wait()
            for param, offset, count, buffer_offset in destinations:
                param.reshape(-1)[offset:offset + count].copy_(
                    buffer[buffer_offset:buffer_offset + count])
        pending = []

    for params in groups.values():
        ordered = sorted(params, key=lambda param: optimizer.spectral_params[param])
        bucket_elements = (64 * 1024 * 1024) // ordered[0].element_size()
        for owner in range(world_size):
            parts = []
            destinations = []
            used = 0

            def flush():
                nonlocal parts, destinations, used
                if not parts:
                    return
                buffer = torch.cat(parts)
                handle = dist.broadcast(buffer, src=owner, async_op=True)
                pending.append((buffer, handle, destinations))
                parts, destinations, used = [], [], 0
                if len(pending) >= 4:
                    finish_pending()

            for index, param in enumerate(ordered):
                if index % world_size != owner:
                    continue
                flat = param.reshape(-1)
                offset = 0
                while offset < flat.numel():
                    take = min(bucket_elements - used, flat.numel() - offset)
                    parts.append(flat[offset:offset + take])
                    destinations.append((param, offset, take, used))
                    used += take
                    offset += take
                    if used == bucket_elements:
                        flush()
            flush()
    finish_pending()


@torch.no_grad()
def vocab_sgd_step(optimizer, *, chunk_elements=FAST_FROZEN_CHUNK_ELEMENTS):
    """Update vocabulary latents with one global LR and an optional row RMS cap."""
    for group in optimizer.param_groups:
        if not group.get("vocab_sgd", False):
            continue
        lr = float(group["lr"])
        initial_lr = float(group.get("initial_lr", lr))
        beta1 = float(group.get("vocab_beta1", 0.80))
        target_p99_rms = float(group.get("vocab_target_p99_rms", 0.0))
        max_row_rms = float(group.get("vocab_max_row_rms", 0.0))
        fp32_state = bool(group.get("vocab_fp32_state", False))
        wd = float(group.get("weight_decay", 0.0))
        for param in group["params"]:
            if param.grad is None:
                continue
            state = optimizer.state[param]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32 if fp32_state else torch.bfloat16)
                state["step"] = 0
            state["step"] = t = int(state.get("step", 0)) + 1
            bc = 1.0 - beta1 ** t if beta1 > 0.0 else 1.0
            num_rows = param.size(0)
            row_elems = param.numel() // num_rows
            rows_per_chunk = max(1, chunk_elements // row_elems)
            row_rms = torch.empty(num_rows, dtype=torch.float32, device=param.device)
            exp_avg = state["exp_avg"]
            for start in range(0, num_rows, rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                stored = exp_avg[rows]
                m = stored.float().lerp_(param.grad[rows].float(), 1.0 - beta1)
                stored.copy_(m)
                row_rms[rows] = (m / bc).square_().mean(dim=(1, 2)).sqrt_()
                del m

            med_rms, p99_rms = torch.quantile(row_rms, row_rms.new_tensor([0.50, 0.99])).tolist()
            max_rms = float(row_rms.max())
            zero_frac = float((row_rms == 0.0).float().mean())
            if target_p99_rms > 0.0:
                ratio = lr / initial_lr if initial_lr > 0.0 else 0.0
                eff_lr = ratio * target_p99_rms / p99_rms if p99_rms > 1e-30 else 0.0
                eff_max_row = ratio * max_row_rms
                decay_lr = ratio
            else:
                eff_lr = decay_lr = lr
                eff_max_row = max_row_rms

            for start in range(0, num_rows, rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                # Keep the EMA intact when the stored state is already FP32.
                m_hat = exp_avg[rows].to(dtype=torch.float32, copy=True).div_(bc)
                if eff_max_row > 0.0:
                    r = row_rms[rows].clamp_min(1e-30)
                    row_scale = torch.clamp_max(eff_max_row / r, eff_lr)
                    m_hat.mul_(row_scale[:, None, None])
                else:
                    m_hat.mul_(eff_lr)
                if wd > 0.0:
                    param[rows].mul_(1.0 - decay_lr * wd)
                param[rows].sub_(m_hat.to(param.dtype))
                del m_hat
            optimizer._vocab_last = dict(step=t, eff_lr=eff_lr, p99_row_rms=p99_rms,
                                         med_row_rms=med_rms, max_row_rms=max_rms, zero_row_frac=zero_frac)


def _patch_muon_step(optimizer, rank, world_size, shard_muon, batch_size, equal_aspect=False, *,
                     hysteretic_sign_gate=False, commit_margin=0.0, circuit_aspect=False, servo_scale=1.0,
                     ns_steps=5, momentum_mode="legacy_add", beta1=None, bias_correct=False,
                     fp32_state=False, tail_layers: int = 0, tail_mult: float = 1.0,
                     tikhonov_c: float = 0.0, tikhonov_warmup: int = 10):
    original_step = optimizer.step

    def step(*args, **kwargs):
        from unittest.mock import patch

        vocab_groups = []
        try:
            if world_size > 1:
                if getattr(optimizer, "_wave5_coalesced_sync", False):
                    sync = synchronize_gradients_coalesced
                else:
                    sync = getattr(optimizer, "_wave5_sync_fn", synchronize_gradients_coalesced)
                sync(optimizer, world_size)
                optimizer._wave5_sync_done = True
            fast_muon_step_all(optimizer, rank, world_size, shard_muon, batch_size,
                               equal_aspect=equal_aspect, hysteretic_sign_gate=hysteretic_sign_gate,
                               commit_margin=commit_margin, circuit_aspect=circuit_aspect, servo_scale=servo_scale,
                               ns_steps=ns_steps, momentum_mode=momentum_mode, beta1=beta1,
                               bias_correct=bias_correct, fp32_state=fp32_state,
                               tail_layers=tail_layers, tail_mult=tail_mult,
                               tikhonov_c=tikhonov_c, tikhonov_warmup=tikhonov_warmup)
            vocab_sgd_step(optimizer)
            for group in optimizer.param_groups:
                if group.get("vocab_sgd", False):
                    vocab_groups.append((group, group["params"]))
                    group["params"] = []
            with patch("src.binary17b_lab._muon_ns_step", lambda *unused, **ignored: None):
                return original_step(*args, **kwargs)
        finally:
            for group, params in vocab_groups:
                group["params"] = params
            optimizer._wave5_sync_done = False

    optimizer.step = step
    return original_step


@contextmanager
def FastMuonPatch(optimizer, *, rank=0, world_size=1, shard_muon=False, batch_size=16,
                  equal_aspect=False, hysteretic_sign_gate=False, commit_margin=0.0,
                  circuit_aspect=False, servo_scale=1.0, ns_steps=5,
                  momentum_mode="legacy_add", beta1=None, bias_correct=False, fp32_state=False,
                  tail_layers: int = 0, tail_mult: float = 1.0,
                  tikhonov_c: float = 0.0, tikhonov_warmup: int = 10):
    original = _patch_muon_step(optimizer, rank, world_size, shard_muon, batch_size,
                                equal_aspect=equal_aspect, hysteretic_sign_gate=hysteretic_sign_gate,
                                commit_margin=commit_margin, circuit_aspect=circuit_aspect, servo_scale=servo_scale,
                                ns_steps=ns_steps, momentum_mode=momentum_mode, beta1=beta1,
                                bias_correct=bias_correct, fp32_state=fp32_state,
                                tail_layers=tail_layers, tail_mult=tail_mult,
                                tikhonov_c=tikhonov_c, tikhonov_warmup=tikhonov_warmup)
    try:
        yield
    finally:
        optimizer.step = original


@torch.no_grad()
def synchronize_gradients_coalesced(optimizer, size, bucket_bytes=64 * 1024 * 1024):
    if size <= 1:
        return
    pending = []
    elements = 0

    def flush():
        nonlocal pending, elements
        if not pending:
            return
        flat = torch.cat([p.grad.detach().reshape(-1).float() for p in pending])
        dist.all_reduce(flat)
        flat.div_(size)
        offset = 0
        for param in pending:
            count = param.grad.numel()
            param.grad.copy_(flat[offset:offset + count].view_as(param.grad))
            offset += count
        pending, elements = [], 0

    max_elements = max(1, bucket_bytes // 4)
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is None:
                continue
            if elements and elements + param.grad.numel() > max_elements:
                flush()
            pending.append(param)
            elements += param.grad.numel()
    flush()


@torch.no_grad()
def gather_sharded_muon_state(optimizer, rank, world_size, *, fp32_state=False):
    """Broadcast owner momentum and optional noise variance into complete state."""
    if world_size <= 1:
        return
    groups = _muon_groups(optimizer, include_without_grad=True)
    for params in groups.values():
        ordered = sorted(params, key=lambda param: optimizer.spectral_params[param])
        for index, param in enumerate(ordered):
            owner = index % world_size
            state = optimizer.state[param]
            dtype = torch.float32 if fp32_state else torch.bfloat16
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(param, dtype=dtype)
                state["step"] = 0
            elif state["exp_avg"].dtype != dtype:
                state["exp_avg"] = state["exp_avg"].to(dtype=dtype)
            if rank != owner:
                state["exp_avg"] = torch.empty_like(param, dtype=dtype)
                state["step"] = 0
            dist.broadcast(state["exp_avg"], src=owner)
            step = state.get("step", 0) if rank == owner else 0
            has_variance = rank == owner and "v_ema" in state
            # Share the FP64 variance in the same broadcast as the integer step.
            scalars = torch.tensor([step, int(has_variance), 0], dtype=torch.int64, device=param.device)
            variance = scalars[2:].view(torch.float64)
            if has_variance:
                variance.fill_(float(state["v_ema"]))
            dist.broadcast(scalars, src=owner)
            step, has_variance, _ = scalars.tolist()
            state["step"] = step
            if has_variance == 1:
                state["v_ema"] = variance.item()
            else:
                state.pop("v_ema", None)


@torch.no_grad()
def cast_muon_state_fp32(optimizer):
    """Upgrade Muon momentum buffers in the optimizer state to FP32."""
    for params in _muon_groups(optimizer, include_without_grad=True).values():
        for param in params:
            state = optimizer.state[param]
            if "exp_avg" in state and state["exp_avg"].dtype != torch.float32:
                state["exp_avg"] = state["exp_avg"].to(dtype=torch.float32)


@torch.no_grad()
def restore_sharded_muon_state(optimizer, rank, world_size):
    """Restore complete checkpoint state, then retain momentum only on owners."""
    if world_size <= 1:
        return
    groups = _muon_groups(optimizer, include_without_grad=True)
    for params in groups.values():
        ordered = sorted(params, key=lambda param: optimizer.spectral_params[param])
        for index, param in enumerate(ordered):
            if index % world_size != rank:
                state = optimizer.state[param]
                state.pop("exp_avg", None)
                state.pop("step", None)
                state.pop("v_ema", None)

