#!/usr/bin/env python3
"""Measure pre-update gradient autocorrelation and sign turnover on matched PTQ steps."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
from statistics import fmean, pstdev
import sys
import tempfile
import time
from unittest.mock import patch

import torch


VOCAB_SIZE = 151669
LAT_CLIP = 4.0
PROJECTION_PATHS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
STRATA = ("all", "d0", "bl", "mid", "int")
DEPTH_STRATA = ("all", "d0", "int")
SPECTRAL_LAYERS = (0, 13, 14, 27)
SPECTRAL_PROJECTIONS = ("self_attn.q_proj", "mlp.down_proj")
RING_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


@dataclass(frozen=True)
class Arm:
    momentum_mode: str
    beta1: float | None
    bias_correct: bool
    fp32_state: bool
    rms_scale: float
    update: str = "all"

    def muon_options(self):
        return dict(momentum_mode=self.momentum_mode, beta1=self.beta1,
                    bias_correct=self.bias_correct, fp32_state=self.fp32_state)


ARMS = {
    "nyquist_notch": Arm("nyquist_notch", None, False, True, 0.0486),
    "ema80": Arm("ema", 0.80, True, True, 0.0230),
    "legacy_add": Arm("legacy_add", 0.90, False, False, 0.0400),
    "ctrl_zeroflip": Arm("nyquist_notch", None, False, True, 0.0, "scales_and_norms"),
    "ctrl_freeze_all": Arm("nyquist_notch", None, False, True, 0.0, "none"),
}


def configure_arm(name, batch_tokens, rms_override):
    arm = ARMS[name]
    if arm.update != "all":
        return arm
    rms = arm.rms_scale * math.sqrt(batch_tokens / 16384)
    return replace(arm, rms_scale=rms if rms_override is None else rms_override)


def load_wave5_helpers():
    """Load the bundled training helpers."""
    import run_wave23_gird as baseline
    import run_wave5_v2_ddp as wave5

    return baseline, wave5


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=path.name + ".",
                                     suffix=".tmp", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class Probe:
    name: str
    layer: int
    parameter: torch.nn.Parameter
    strata: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_parameter(cls, name, layer, parameter):
        magnitude = parameter.detach().flatten().abs()
        strata = torch.full_like(magnitude, 3, dtype=torch.uint8)
        for index, bound in ((2, 0.40), (1, 0.12), (0, 0.01)):
            strata.masked_fill_(magnitude < bound, index)
        return cls(name, layer, parameter, strata)


def layer_name(layer):
    return f"L{layer:02d}"


def stratum_masks(labels):
    return tuple(labels == index for index in range(len(STRATA) - 1))


def stratified_sums(values, masks):
    return torch.stack((values.sum(), *(torch.where(mask, values, 0).sum() for mask in masks)))


def stratified_counts(mask, strata):
    # Each projection fits in int32. Layer reductions promote counts to int64.
    return torch.stack((mask.sum(dtype=torch.int32), *((mask & group).sum(dtype=torch.int32) for group in strata)))


def cosine(dot, current_sq, previous_sq):
    if current_sq <= 0 or previous_sq <= 0:
        return None
    return max(-1.0, min(1.0, dot / math.sqrt(current_sq * previous_sq)))


def lag_windows(pairs, steps):
    # Each row holds a step number, dot product, and the two squared norms.
    windows = {"all_valid_t": pairs}
    if steps > 12:
        windows["t_ge_8"] = [pair for pair in pairs if pair[0] >= 8]
    report = {}
    for name, rows in windows.items():
        values = []
        for _, dot, current_sq, previous_sq in rows:
            value = cosine(dot, current_sq, previous_sq)
            if value is not None:
                values.append(value)
        totals = [math.fsum(column) for column in zip(*(row[1:] for row in rows))]
        report[name] = dict(mean=fmean(values) if values else None,
                            std=pstdev(values) if values else None,
                            pooled=cosine(*totals) if totals else None,
                            n_pairs=len(rows), n_valid=len(values))
    return report


def wide_matrix(tensor):
    matrix = tensor.flatten(1)
    return matrix if matrix.shape[0] <= matrix.shape[1] else matrix.T


@torch.no_grad()
def spectral_basis(tensor):
    with torch.amp.autocast(tensor.device.type, enabled=False):
        matrix = wide_matrix(tensor.float())
        rank = min(128, min(matrix.shape) // 2)
        if rank == 0:
            raise ValueError("Spectral lag requires at least two rows and columns")
        left, _, _right = torch.linalg.svd(matrix, full_matrices=False)
        return left[:, :rank].contiguous()


class SpectralLagAccumulator:
    """Track a fixed top-left singular subspace and its orthogonal complement."""

    def __init__(self, bases, ring_dtype, stride):
        self.bases = bases
        self.ring_dtype = ring_dtype
        self.stride = stride
        self.previous_top = {}
        self.previous_full = {}
        self.pairs = {name: [] for name in bases}

    def capture(self, name, step, gradient, current, previous, retain):
        basis, source = self.bases[name]
        if basis is None:
            basis = spectral_basis(gradient)
            self.bases[name] = (basis, source)

        if self.stride > 1:
            # The lag ring is strided. Keep just lag one at full resolution here.
            snapshot = gradient.detach().flatten().to(dtype=self.ring_dtype)
            current = snapshot.float()
            if step:
                previous = self.previous_full[name].to(device=current.device, dtype=torch.float32)

        top = (basis.T @ wide_matrix(current.view_as(gradient))).flatten()
        if step:
            previous_top = self.previous_top[name]
            whole = torch.stack((current.dot(previous), current.dot(current), previous.dot(previous)))
            head = torch.stack((top.dot(previous_top), top.dot(top), previous_top.dot(previous_top)))
            # Roundoff can make a squared residual slightly negative.
            tail = whole - head
            self.pairs[name].append(torch.stack((head, torch.cat((tail[:1], tail[1:].clamp_min(0))))))
        if retain:
            self.previous_top[name] = top
            if self.stride > 1:
                if name in self.previous_full:
                    self.previous_full[name].copy_(snapshot)
                else:
                    self.previous_full[name] = snapshot.to(device="cpu", copy=True)

    def report(self, steps):
        def summarize(rows):
            return {section: lag_windows([(index, *terms) for index, terms in enumerate(values, 1)], steps)
                    for section, values in zip(("top", "tail"), rows, strict=True)}

        by_tensor = {}
        pooled = None
        for name, (basis, source) in self.bases.items():
            pairs = self.pairs[name]
            if pairs:
                values = torch.stack(pairs, dim=1).to(device="cpu", dtype=torch.float64)
                if not values.isfinite().all():
                    raise FloatingPointError(f"Non-finite spectral gradient statistic for {name}")
            else:
                values = torch.empty((2, 0, 3), dtype=torch.float64)
            by_tensor[name] = dict(source=source, rank=basis.shape[1], **summarize(values.tolist()))
            pooled = values if pooled is None else pooled + values
        return dict(by_tensor=by_tensor, overall=summarize(pooled.tolist()) if pooled is not None else {})


class LagAccumulator:
    """Reduce per-step dot products by layer using a bounded CPU gradient ring."""

    def __init__(self, probes, *, steps, max_lag, stride, ring_dtype, spectral_bases):
        self.probes = probes
        self.steps = steps
        self.max_lag = max_lag
        self.stride = stride
        self.ring_dtype = ring_dtype
        self.layers = sorted({probe.layer for probe in probes})
        self.capacity = min(steps - 1, max_lag)
        self.ring = [{} for _ in range(self.capacity)]
        self.spectral = SpectralLagAccumulator(spectral_bases, ring_dtype, stride)
        self.rows = []

    @torch.no_grad()
    def capture(self):
        step = len(self.rows)
        if step >= self.steps:
            raise RuntimeError("Optimizer stepped more often than expected")
        by_layer = {layer: [] for layer in self.layers}
        keep = self.capacity > 0 and step + 1 < self.steps
        for probe in self.probes:
            gradient = probe.parameter.grad
            if gradient is None:
                raise RuntimeError(f"No accumulated gradient for {probe.name} at step {step}")
            sample = gradient.detach().flatten()[::self.stride]
            snapshot = sample.to(dtype=self.ring_dtype)
            current = snapshot.float()
            masks = stratum_masks(probe.strata[::self.stride])
            rms_sq = stratified_sums(sample.square(), masks)
            squared = rms_sq if self.ring_dtype == torch.float32 else stratified_sums(current.square(), masks)
            dots = []
            spectral = probe.name in self.spectral.bases
            previous_one = None
            for lag in range(1, min(step, self.max_lag) + 1):
                stored = self.ring[(step - lag) % self.capacity][probe.name]
                previous = stored.to(device=current.device, dtype=torch.float32)
                dots.append(stratified_sums(current * previous, masks))
                if spectral and lag == 1 and self.stride == 1:
                    previous_one = previous
                del previous
            if spectral:
                self.spectral.capture(probe.name, step, gradient, current, previous_one, keep)
            by_layer[probe.layer].append(torch.stack((rms_sq, squared, *dots)))
            if keep:
                slot = self.ring[step % self.capacity]
                if probe.name in slot:
                    slot[probe.name].copy_(snapshot)
                else:
                    slot[probe.name] = snapshot.to(device="cpu", copy=True).contiguous()

        reduced = [torch.stack(by_layer[layer]).sum(dim=0, dtype=torch.float64) for layer in self.layers]
        rows = torch.stack(reduced).tolist()
        if any(not math.isfinite(value) for layer in rows for row in layer for value in row):
            raise FloatingPointError(f"Non-finite gradient statistic at step {step}")
        self.rows.append(rows)

    def report(self):
        def group(layers, strata, max_lag):
            indices = [self.layers.index(layer) for layer in layers]
            # Empty depth groups have the same shape and zero norms.
            rows = [
                [[math.fsum(layers_at_step[i][j][k] for i in indices) for k in range(len(STRATA))]
                 for j in range(len(layers_at_step[0]))]
                for layers_at_step in self.rows
            ]
            metrics = {}
            for stratum in strata:
                column = STRATA.index(stratum)
                metrics[stratum] = {}
                for lag in range(1, max_lag + 1):
                    pairs = [(step, rows[step][1 + lag][column], rows[step][1][column],
                              rows[step - lag][1][column]) for step in range(lag, self.steps)]
                    metrics[stratum][str(lag)] = lag_windows(pairs, self.steps)
            return metrics, rows

        overall, rows = group(self.layers, STRATA, self.max_lag)
        sampled = [stratified_counts(torch.ones_like(probe.strata[::self.stride], dtype=torch.bool),
                                     stratum_masks(probe.strata[::self.stride]))
                   for probe in self.probes]
        counts = torch.stack(sampled).sum(0).tolist()
        rms = {name: dict(sampled_elements=count,
                          mean_grad_rms=fmean(math.sqrt(row[0][index] / count) for row in rows) if count else None)
               for index, (name, count) in enumerate(zip(STRATA, counts, strict=True))}
        group_lag = min(2, self.max_lag)
        depth = {name: group([layer for layer in self.layers if (layer < 14) == lower], DEPTH_STRATA, group_lag)[0]
                 for name, lower in (("lower", True), ("upper", False))}
        layers = {layer_name(layer): group([layer], DEPTH_STRATA, group_lag)[0] for layer in self.layers}
        spectral = self.spectral.report(self.steps)
        return dict(overall=overall, by_depth=depth, by_layer=layers), rms, spectral


class FlipTracker:
    """Count exact sign crossings on the full probe tensors."""

    @torch.no_grad()
    def __init__(self, probes):
        self.probes = probes
        self.layers = sorted({probe.layer for probe in probes})
        self.initial = {p.name: p.parameter.detach().flatten() >= 0 for p in probes}
        self.previous = self.initial.copy()
        self.ever = {name: torch.zeros_like(signs) for name, signs in self.initial.items()}
        self.steps = []

    def reduce_layers(self, values):
        return torch.stack([torch.stack(values[layer]).sum(dim=0) for layer in self.layers]).tolist()

    @torch.no_grad()
    def capture(self):
        counts = {layer: [] for layer in self.layers}
        for probe in self.probes:
            current = probe.parameter.detach().flatten() >= 0
            crossed = current != self.previous[probe.name]
            self.ever[probe.name].logical_or_(crossed)
            self.previous[probe.name] = current
            counts[probe.layer].append(stratified_counts(crossed, stratum_masks(probe.strata)))
        rows = self.reduce_layers(counts)
        self.steps.append(rows)
        return sum(row[0] for row in rows)

    @torch.no_grad()
    def report(self):
        counts = {layer: [] for layer in self.layers}
        for probe in self.probes:
            masks = stratum_masks(probe.strata)
            initial = self.initial[probe.name]
            net = self.previous[probe.name] != initial
            sizes = torch.stack((initial.new_tensor(initial.numel(), dtype=torch.long),
                                 *(mask.sum(dtype=torch.int32) for mask in masks)))
            counts[probe.layer].append(torch.stack((sizes, stratified_counts(net, masks),
                                                   stratified_counts(self.ever[probe.name], masks))))
        totals = self.reduce_layers(counts)

        def group(indices):
            metrics = {}
            for column, stratum in enumerate(STRATA):
                size, net, ever = [sum(totals[i][j][column] for i in indices) for j in range(3)]
                steps = [sum(row[i][column] for i in indices) for row in self.steps]
                gross = sum(steps)
                metrics[stratum] = dict(
                    elements=size, gross_flips=gross, net_flips=net, unique_ever_flipped=ever,
                    gross_to_net_ratio=gross / net if net else None,
                    gross_frac_per_step=gross / (size * len(steps)) if size else None,
                    net_frac=net / size if size else None,
                    step_gross_flips=steps,
                )
            return metrics

        overall = group(range(len(self.layers)))
        return dict(overall=overall, by_layer={layer_name(layer): group([i])
                                              for i, layer in enumerate(self.layers)},
                    step_gross_flips=overall["all"]["step_gross_flips"])


@contextmanager
def capture_before_update(optimizer, capture, arm, latents):
    update = optimizer.step

    def step(*args, **kwargs):
        capture()
        if arm.update == "none":
            return None
        if arm.update == "scales_and_norms":
            for latent in latents:
                latent.grad = None
        return update(*args, **kwargs)

    with patch.object(optimizer, "step", step):
        yield


def make_optimizer(lab, student, args, arm):
    factor = math.sqrt(args.batch_tokens / 16384)
    return lab.make_optimizer(student, lr=args.lr, scale_lr=args.scale_lr * factor,
                              norm_lr=args.norm_lr * factor, beta2=args.beta2,
                              lat_wd=args.lat_wd if arm.update == "all" else 0.0,
                              lat_opt="muon_ns", muon_rms_scale=arm.rms_scale,
                              muon_depth_mult=args.muon_depth_mult)


def checkpoint_momenta(optimizer, saved):
    """Resolve saved optimizer IDs using lab.make_optimizer's parameter order."""
    if saved is None:
        return {}
    states = saved["state"]
    momenta = {}
    for group, saved_group in zip(optimizer.param_groups, saved["param_groups"], strict=True):
        for param, key in zip(group["params"], saved_group["params"], strict=True):
            if param not in optimizer.spectral_params:
                continue
            state = states.get(key, {})
            average = state.get("exp_avg")
            if average is None:
                continue
            name = optimizer.spectral_params[param]
            if average.shape != param.shape or not average.is_floating_point():
                raise ValueError(f"Saved exp_avg for {name} has an incompatible shape or dtype")
            momenta[name] = (average, int(state.get("step", 0)))
    return momenta


def seed_notch_previous(optimizer, momenta):
    for name in optimizer.spectral_params.values():
        state = momenta.get(name)
        if state is None or state[0].dtype != torch.float32 or state[1] < 1:
            raise ValueError(f"--warmstart-notch-prev needs a populated FP32 notch exp_avg for {name}")
    for param, name in optimizer.spectral_params.items():
        # A positive age makes the next update mix g_0 with the saved previous gradient.
        optimizer.state[param].update(exp_avg=momenta[name][0].to(param.device, copy=True), step=1)


@torch.no_grad()
def summarize_tikhonov(optimizer, arm, step, *, final=False):
    telemetry = getattr(optimizer, "_tikhonov_last", {})
    spectral_names = {f"model.layers.{layer}.{projection}"
                      for layer in SPECTRAL_LAYERS for projection in SPECTRAL_PROJECTIONS}
    by_param = {name: row.copy() for name, row in telemetry.items() if name in spectral_names}
    if final:
        for group in optimizer.param_groups:
            beta = group["betas"][0] if arm.beta1 is None else arm.beta1
            for param in group["params"]:
                name = optimizer.spectral_params.get(param)
                if name not in by_param:
                    continue
                probe = by_param[name]
                sigma_mp = probe["sigma_mp"]
                ratio = None
                if sigma_mp > 0.0:
                    state = optimizer.state[param]
                    matrix = wide_matrix(state["exp_avg"].float())
                    s_max = float(torch.linalg.matrix_norm(matrix, ord=2).item())
                    ratio = s_max / (1.0 - beta ** state["step"]) / sigma_mp
                probe["s_max_over_sigma_mp"] = ratio
    fractions = [row["d_eff_frac"] for row in telemetry.values()]
    return dict(step=step, mean_d_eff_frac=fmean(fractions) if fractions else None,
                min_d_eff_frac=min(fractions, default=None), max_d_eff_frac=max(fractions, default=None),
                mean_lam=fmean(row["lam"] for row in telemetry.values()) if telemetry else None,
                mean_sigma_mp=fmean(row["sigma_mp"] for row in telemetry.values()) if telemetry else None,
                by_param=by_param)


def run_arm(args, name, *, student, teacher, stream, wave5, device, probes, spectral_bases, momenta):
    start = time.monotonic()
    lab, fast_ops = wave5.lab, wave5.fast_ops
    arm = configure_arm(name, args.batch_tokens, args.rms_scale_override)
    warmstart = name == "nyquist_notch" and args.warmstart_notch_prev
    optimizer = make_optimizer(lab, student, args, arm)
    optimizer.num_layers = int(student.config.num_hidden_layers)
    if warmstart:
        seed_notch_previous(optimizer, momenta)

    # Include every optimizer latent in the control, even outside the probe layers.
    latents = [module.w_lat for module in lab.quantized_modules(student) if hasattr(module, "w_lat")]
    ring_dtype = RING_DTYPES[args.ring_dtype]
    lags = LagAccumulator(probes, steps=args.steps, max_lag=args.max_lag, stride=args.stride,
                          ring_dtype=ring_dtype, spectral_bases=spectral_bases)
    flips = FlipTracker(probes)
    step_kl = []
    tikhonov = [] if args.muon_tikhonov_c > 0.0 and arm.update == "all" else None

    def capture():
        with torch.amp.autocast("cuda", enabled=False):
            lags.capture()

    with ExitStack() as stack:
        stack.enter_context(fast_ops.install_fast_ops(lab, fused_kl=True, fast_hard_ste=True,
                                                      fp16_scale_ste=args.fp16_scale_ste))
        if arm.update == "all":
            stack.enter_context(fast_ops.FastMuonPatch(optimizer, equal_aspect=args.equal_aspect_muon,
                                                       tail_layers=args.muon_tail_layers, tail_mult=args.muon_tail_mult,
                                                       tikhonov_c=args.muon_tikhonov_c,
                                                       tikhonov_warmup=args.muon_tikhonov_warmup,
                                                       **arm.muon_options()))
        else:
            # train_step projects latents after optimizer.step. The controls freeze
            # latent magnitudes as well as signs, including values beyond lat_clip.
            stack.enter_context(patch.object(lab.Q10Linear, "project_latent", lambda self: None))
        stack.enter_context(capture_before_update(optimizer, capture, arm, latents))
        for step in range(args.steps):
            offset = args.token_offset + step * args.batch_tokens
            batches = stream.batches(offset, args.batch_tokens, args.seq_len,
                                     args.micro_batch_tokens // args.seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16_autocast):
                kl, _ = lab.train_step(
                    student, teacher, batches, optimizer, vocab_size=VOCAB_SIZE,
                    chunk_positions=args.kl_chunk_positions, norm_wd=args.norm_wd,
                    renorm_rho=args.renorm_rho if arm.update == "all" else None,
                )
            if tikhonov is not None:
                tikhonov.append(summarize_tikhonov(optimizer, arm, step + 1, final=step + 1 == args.steps))
            if args.quotient_vocab_phi and arm.update != "none":
                wave5.project_quotient_vocab_phi(student)
            kl = float(kl)
            if not math.isfinite(kl):
                raise FloatingPointError(f"{name} step {step} returned non-finite KL")
            step_kl.append(kl)
            gross = flips.capture()
            if arm.update != "all" and gross != 0:
                raise AssertionError(f"{name} step {step} changed {gross} probe signs")
            if len(lags.rows) != step + 1:
                raise RuntimeError(f"{name} step {step} did not capture exactly one gradient")

    flip_report = flips.report()
    lag_report, rms, spectral = lags.report()
    total = flip_report["overall"]["all"]["elements"]
    for stratum, row in rms.items():
        row["frac"] = flip_report["overall"][stratum]["elements"] / total

    gradient_ring_bytes = sum(tensor.numel() * tensor.element_size()
                              for slot in lags.ring for tensor in slot.values())
    gradient_ring_bytes += sum(tensor.numel() * tensor.element_size()
                               for tensor in lags.spectral.previous_full.values())
    return dict(
        settings=dict(**arm.muon_options(), muon_rms_scale=arm.rms_scale, update=arm.update,
                      lr=args.lr if arm.update == "all" else 0.0,
                      scale_lr=optimizer.param_groups[0]["lr"] if arm.update != "none" else 0.0,
                      norm_lr=optimizer.param_groups[1]["lr"] if arm.update != "none" else 0.0,
                      lat_wd=args.lat_wd if arm.update == "all" else 0.0,
                      muon_tail_layers=args.muon_tail_layers, muon_tail_mult=args.muon_tail_mult,
                      muon_tikhonov_c=args.muon_tikhonov_c, muon_tikhonov_warmup=args.muon_tikhonov_warmup,
                      warmstart_notch_prev=warmstart),
        elapsed_sec=time.monotonic() - start, step_kl=step_kl, mean_step_kl=fmean(step_kl),
        gradient_lag=lag_report, gradient_strata=rms, spectral_lag=spectral, flips=flip_report,
        tikhonov=tikhonov,
        gradient_ring_bytes=gradient_ring_bytes,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )


def print_progress(name, report):
    def display(value):
        return "NA" if value is None else f"{value:.3f}"

    labels = []
    for stratum in DEPTH_STRATA:
        lags = report["gradient_lag"]["overall"][stratum]
        values = [lags[str(lag)]["all_valid_t"]["mean"] if str(lag) in lags else None for lag in (1, 2)]
        flips = report["flips"]["overall"][stratum]
        labels.append(f"{stratum} cos=({', '.join(map(display, values))}) gross/net="
                      f"{display(flips['gross_to_net_ratio'])}")
    print(f"{name} {report['elapsed_sec']:.1f}s KL={report['mean_step_kl']:.6f} | "
          + " | ".join(labels), flush=True)


def run(args, device):
    baseline, wave5 = load_wave5_helpers()
    stream = baseline.TokenStream(args.train_tokens, vocab_size=VOCAB_SIZE,
                                  total_tokens=args.token_offset + args.steps * args.batch_tokens)
    student, ancestry = baseline.restore_checkpoint_student(
        args.checkpoint, args.teacher, freeze_vocab_signs=True,
        include_optimizer_state=args.spectral_lag or args.warmstart_notch_prev,
    )
    saved_optimizer = ancestry.pop("optimizer_state", None)
    if (ancestry["mode"] != "hard_ste" or not ancestry["quarot"] or not ancestry["quantize_vocab"]
            or ancestry["checkpoint_vocab_size"] != VOCAB_SIZE):
        raise ValueError(f"Expected a hard-STE QuaRot checkpoint with vocabulary {VOCAB_SIZE}: {ancestry}")
    momenta = {}
    if saved_optimizer is not None:
        optimizer = make_optimizer(wave5.lab, student, args, ARMS["nyquist_notch"])
        momenta = checkpoint_momenta(optimizer, saved_optimizer)
        del optimizer, saved_optimizer

    for module in wave5.lab.quantized_modules(student):
        module.lat_clip = LAT_CLIP
    # The restorer uses mmap and assigns the checkpoint's CPU tensors. Retain
    # those detached storages while moving the only live student to the GPU.
    snapshot = student.state_dict()
    extra_buffers = {name: buffer.detach() for name, buffer in student.named_buffers() if name not in snapshot}
    student.to(device).train()
    wave5.fast_ops.enable_selective_checkpointing(student, args.ckpt_layers)

    probes = []
    spectral_bases = {}
    for layer in sorted(args.layers):
        if layer >= len(student.model.layers):
            raise ValueError(f"Probe layer {layer} is outside the checkpoint")
        for projection in PROJECTION_PATHS:
            name = f"model.layers.{layer}.{projection}"
            latent = student.get_parameter(name + ".w_lat")
            if latent.dtype != torch.float32 or not latent.requires_grad:
                raise ValueError(f"Expected a trainable FP32 latent for {name}")
            probes.append(Probe.from_parameter(name + ".w_lat", layer, latent))
            if args.spectral_lag and layer in SPECTRAL_LAYERS and projection in SPECTRAL_PROJECTIONS:
                if name in momenta:
                    average, _ = momenta[name]
                    basis = spectral_basis(average.to(device=device, dtype=torch.float32))
                    spectral_bases[name + ".w_lat"] = (basis, "checkpoint_exp_avg")
                else:
                    spectral_bases[name + ".w_lat"] = (None, "g_0")
    if not args.warmstart_notch_prev:
        momenta.clear()

    teacher = baseline.Qwen3ForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, local_files_only=True)
    teacher.to(device).eval().requires_grad_(False)
    teacher.config.use_cache = False
    report = dict(settings={key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items() if key != "self_test"},
                  checkpoint=ancestry, vocab_size=VOCAB_SIZE, lat_clip=LAT_CLIP,
                  token_offsets=[args.token_offset + step * args.batch_tokens for step in range(args.steps)],
                  arms={})
    report["settings"]["stratum_bounds"] = [0.01, 0.12, 0.40]
    report["settings"]["g0_basis_arm"] = args.arms[0] if any(
        source == "g_0" for _, source in spectral_bases.values()
    ) else None

    for name in args.arms:
        torch.manual_seed(args.seed)
        student.load_state_dict(snapshot)
        with torch.no_grad():
            for buffer_name, initial in extra_buffers.items():
                student.get_buffer(buffer_name).copy_(initial)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        result = run_arm(args, name, student=student, teacher=teacher, stream=stream, wave5=wave5,
                         device=device, probes=probes, spectral_bases=spectral_bases, momenta=momenta)
        report["arms"][name] = result
        print_progress(name, result)
    write_json(args.output, report)


def self_test():
    # The checkpoint strata are fixed while signs cross and return.
    initial = torch.tensor([[0.005, -0.01, 0.12, -0.40], [0.007, 0.04, -0.20, 0.70]])
    latent = torch.nn.Parameter(initial.clone())
    probe = Probe.from_parameter("mock.w_lat", 0, latent)
    direction = torch.arange(1, 9, dtype=torch.float32).view_as(latent)
    lags = LagAccumulator([probe], steps=14, max_lag=2, stride=1,
                          ring_dtype=torch.float32, spectral_bases={})
    for step in range(14):
        latent.grad = direction * (-1) ** step
        lags.capture()
    lag, rms, _ = lags.report()
    for stratum in STRATA:
        for order, expected in (("1", -1.0), ("2", 1.0)):
            for window in ("all_valid_t", "t_ge_8"):
                result = lag["overall"][stratum][order][window]
                assert math.isclose(result["mean"], expected, abs_tol=1e-6)
                assert math.isclose(result["pooled"], expected, abs_tol=1e-6)
                assert math.isclose(result["std"], 0.0, abs_tol=1e-6)
    assert rms["d0"]["sampled_elements"] == 2
    assert [rms[name]["sampled_elements"] for name in STRATA] == [8, 2, 2, 2, 2]

    # The first left singular vector spans row one. Row two is the tail.
    anchor = torch.tensor([[4.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    spectral = LagAccumulator([probe], steps=2, max_lag=1, stride=2, ring_dtype=torch.bfloat16,
                              spectral_bases={probe.name: (spectral_basis(anchor), "checkpoint_exp_avg")})
    latent.grad = anchor.clone()
    spectral.capture()
    latent.grad = anchor.clone()
    latent.grad[0].neg_()
    spectral.capture()
    _, _, spectrum = spectral.report()
    assert math.isclose(spectrum["overall"]["top"]["all_valid_t"]["pooled"], -1.0, abs_tol=1e-6)
    assert math.isclose(spectrum["overall"]["tail"]["all_valid_t"]["pooled"], 1.0, abs_tol=1e-6)

    for steps, expected_net in ((4, 0), (3, 1)):
        with torch.no_grad():
            latent.copy_(initial)
            tracker = FlipTracker([probe])
            for _ in range(steps):
                latent[0, 0].neg_()
                assert tracker.capture() == 1
        flips = tracker.report()["overall"]["d0"]
        assert (flips["gross_flips"], flips["net_flips"], flips["unique_ever_flipped"]) == (steps, expected_net, 1)
        assert flips["gross_to_net_ratio"] == (3.0 if expected_net else None)

    for name, mode, beta, corrected, fp32, rms_scale in (
        ("nyquist_notch", "nyquist_notch", None, False, True, 0.0486),
        ("ema80", "ema", 0.80, True, True, 0.0230),
        ("legacy_add", "legacy_add", 0.90, False, False, 0.0400),
        ("ctrl_zeroflip", "nyquist_notch", None, False, True, 0.0),
        ("ctrl_freeze_all", "nyquist_notch", None, False, True, 0.0),
    ):
        arm = configure_arm(name, 32768, None)
        assert arm.muon_options() == dict(momentum_mode=mode, beta1=beta, bias_correct=corrected, fp32_state=fp32)
        assert math.isclose(arm.rms_scale, rms_scale * math.sqrt(2.0))
        override = configure_arm(name, 32768, 0.05)
        assert override.rms_scale == (0.05 if rms_scale else 0.0)
        with torch.no_grad():
            latent.copy_(initial)
        latent.grad = None
        tracker = FlipTracker([probe])
        scale = torch.nn.Parameter(torch.tensor(1.0))
        opt = torch.optim.SGD([latent, scale], lr=1.0)
        captured = []

        with capture_before_update(opt, lambda: captured.append(latent.grad.clone()), arm, [latent]):
            (latent.sum() + scale).backward()
            opt.step()
        assert len(captured) == 1 and torch.equal(captured[0], torch.ones_like(latent))
        if name.startswith("ctrl_"):
            assert torch.equal(latent, initial) and tracker.capture() == 0
            assert scale.item() == (1.0 if name == "ctrl_freeze_all" else 0.0)
        else:
            assert tracker.capture() == int((initial >= 0).sum())
            assert scale.item() == 0.0

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "nested" / "report.json"
        write_json(output, {"lag": lag, "spectral": spectrum})
        assert json.loads(output.read_text()) == {"lag": lag, "spectral": spectrum}
        write_json(output, {"replaced": True})
        assert json.loads(output.read_text()) == {"replaced": True}
        assert list(output.parent.iterdir()) == [output]
    print("Self-test passed")


def parse_layers(raw):
    try:
        layers = tuple(int(value) for value in raw.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated layer indices") from None
    if len(layers) != len(set(layers)) or min(layers) < 0:
        raise argparse.ArgumentTypeError("layer indices must be distinct and nonnegative")
    return layers


def parse_arms(raw):
    names = tuple(value.strip() for value in raw.split(","))
    if len(names) != len(set(names)) or any(name not in ARMS for name in names):
        raise argparse.ArgumentTypeError(f"expected distinct arms from {', '.join(ARMS)}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--teacher", type=Path, help="Local Qwen3-1.7B teacher directory")
    parser.add_argument("--train-tokens", type=Path, help="Little-endian uint32 token stream")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arms", type=parse_arms, default=",".join(ARMS))
    parser.add_argument("--layers", type=parse_layers, default="0,7,13,14,21,27")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--micro-batch-tokens", type=int, default=8192)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--token-offset", type=int, default=0)
    parser.add_argument("--max-lag", type=int, default=4)
    parser.add_argument("--stride", type=int, default=1, help="Sample gradients only. Sign counts remain full resolution.")
    parser.add_argument("--ring-dtype", choices=RING_DTYPES, default="fp32")
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--scale-lr", type=float, default=0.0045, help="Scale LR at 16,384 batch tokens")
    parser.add_argument("--norm-lr", type=float, default=0.0022, help="Norm LR at 16,384 batch tokens")
    parser.add_argument("--lat-wd", type=float, default=0.01)
    parser.add_argument("--norm-wd", type=float, default=0.0001)
    parser.add_argument("--beta2", type=float, default=0.98)
    parser.add_argument("--renorm-rho", type=float, default=1.08)
    parser.add_argument("--muon-depth-mult", type=float, default=1.5)
    parser.add_argument("--muon-tail-layers", type=int, default=0)
    parser.add_argument("--muon-tail-mult", type=float, default=1.0)
    parser.add_argument("--muon-tikhonov-c", type=float, default=0.0)
    parser.add_argument("--muon-tikhonov-warmup", type=int, default=10)
    parser.add_argument("--rms-scale-override", type=float, help="Absolute Muon RMS scale for updating arms")
    parser.add_argument("--ckpt-layers", type=int, default=22)
    parser.add_argument("--kl-chunk-positions", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    for flag in ("equal-aspect-muon", "quotient-vocab-phi", "fp16-scale-ste", "bf16-autocast", "spectral-lag"):
        parser.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--fresh-resume", dest="warmstart_notch_prev", action="store_false",
                        help="Use fresh optimizer state for every arm (default)")
    resume.add_argument("--warmstart-notch-prev", action="store_true",
                        help="Declare a notch checkpoint and seed the notch arm from its saved previous gradient")
    parser.set_defaults(warmstart_notch_prev=False)
    parser.add_argument("--self-test", action="store_true", help="Run tiny synthetic CPU checks")
    args = parser.parse_args(argv)
    if args.muon_tail_layers < 0:
        parser.error("--muon-tail-layers must be nonnegative")
    if not math.isfinite(args.muon_tail_mult) or args.muon_tail_mult <= 0.0:
        parser.error("--muon-tail-mult must be finite and positive")
    if not math.isfinite(args.muon_tikhonov_c) or args.muon_tikhonov_c < 0.0:
        parser.error("--muon-tikhonov-c must be finite and nonnegative")
    if args.muon_tikhonov_warmup < 1:
        parser.error("--muon-tikhonov-warmup must be >= 1")
    if args.self_test:
        self_test()
        return

    if any(path is None for path in (args.checkpoint, args.teacher, args.train_tokens, args.output)):
        parser.error("--checkpoint, --teacher, --train-tokens, and --output are required")
    tokens = args.train_tokens / "binary8b_train_tokens.bin" if args.train_tokens.is_dir() else args.train_tokens
    output = args.output.resolve()
    if output in (args.checkpoint.resolve(), tokens.resolve()) or output.is_relative_to(args.teacher.resolve()):
        parser.error("--output must be separate from the checkpoint, teacher and token stream")
    if min(args.steps, args.batch_tokens, args.micro_batch_tokens, args.max_lag,
           args.stride, args.kl_chunk_positions) < 1 or args.seq_len < 2:
        parser.error("Counts, stride and maximum lag must be positive, with --seq-len at least 2")
    if args.batch_tokens % args.seq_len or args.micro_batch_tokens % args.seq_len:
        parser.error("Batch and microbatch token counts must be multiples of --seq-len")
    if min(args.token_offset, args.ckpt_layers) < 0 or args.token_offset % args.seq_len:
        parser.error("Checkpoint layer count and token offset must be nonnegative, with sequence-aligned offset")
    numbers = (args.lr, args.scale_lr, args.norm_lr, args.lat_wd, args.norm_wd,
               args.renorm_rho, args.muon_depth_mult, args.rms_scale_override)
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in numbers):
        parser.error("Optimizer settings must be finite and nonnegative")
    if not 0 < args.beta2 < 1:
        parser.error("--beta2 must be in (0, 1)")
    if args.renorm_rho <= 0:
        parser.error("--renorm-rho must be positive")
    if args.warmstart_notch_prev and "nyquist_notch" not in args.arms:
        parser.error("--warmstart-notch-prev requires the nyquist_notch arm")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("The diagnostic requires one CUDA process")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.device(device):
        run(args, device)


if __name__ == "__main__":
    main()
