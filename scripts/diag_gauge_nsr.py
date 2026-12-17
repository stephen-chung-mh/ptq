#!/usr/bin/env python3
"""Audit activation NSR under QK and SwiGLU gauge transformations."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

import torch
from torch.nn import functional as F


VOCAB_SIZE = 151669
NSR_RANKS = (16, 64, 256, 1024)


def load_lab_stack():
    """Load the bundled lab modules."""
    from src import binary17b_lab, gguf_q10, quarot_q10

    return binary17b_lab, gguf_q10, quarot_q10


def q10_rtn(weight, *, fp16_scale=True, lab):
    """Apply the lab's row-wise g128 RTN rule."""
    quantized = torch.empty_like(weight, dtype=torch.float32)
    for rows in lab._row_slices(weight.shape):
        groups = weight[rows].float().unflatten(1, (-1, lab.GROUP_SIZE))
        scale = groups.abs().mean(-1, keepdim=True).clamp_min_(1e-6)
        if fp16_scale:
            scale = scale.half().float()
        quantized[rows] = (lab.sign_nz(groups) * scale).flatten(1)
    return quantized


def _ladder_module():
    import diag_layer_ladder_entropy as ladder

    return ladder


@torch.no_grad()
def activation_samples(lab, model, rows, paths, indices, *, device, batch_size):
    """Capture pre-projection activations using the diag_mr8_cus protocol."""
    ladder = _ladder_module()
    parts = {path: [] for path in paths}
    positions = None

    def capture(path):
        def hook(_module, args):
            x = args[0]
            selected = x.flatten(0, 1).index_select(0, positions)
            parts[path].append(selected.float().cpu())

        return hook

    length = rows.size(1)
    # ``indices`` are ordinals over the non-sink positions. Convert them to
    # flattened physical positions by inserting position zero per sequence.
    indices = indices + 1 + indices.div(length - 1, rounding_mode="floor")
    with ExitStack() as stack:
        for path in paths:
            handle = model.get_submodule(path).register_forward_pre_hook(capture(path))
            stack.callback(handle.remove)
        offset = 0
        for ids in rows.split(batch_size):
            end = offset + ids.numel()
            positions = (indices[(indices >= offset) & (indices < end)] - offset).to(device)
            if len(positions):
                ladder.final_hidden(lab, model, ids.to(device), True)
            offset = end
    return {path: torch.cat(values, dim=0) for path, values in parts.items()}


@torch.no_grad()
def subspace_metrics(weight, reference, x, vh):
    """The global-scalar metric from diag_mr8_cus, kept byte-for-byte in spirit."""
    weight, reference = weight.float(), reference.float()
    ref_sq = reference.square().sum(dtype=torch.float64).clamp_min(1e-30)
    alpha = (weight * reference).sum(dtype=torch.float64) / ref_sq
    error = weight - alpha.to(torch.float32) * reference
    error_sq = error.square().sum(dtype=torch.float64).clamp_min(1e-30)
    width = reference.size(1)
    ranks = [r for r in NSR_RANKS if r < min(x.size(0), width)]
    projection = error @ vh[:max(ranks)].T if ranks else None
    ranked = {}
    for rank in ranks:
        frac = projection[:, :rank].square().sum(dtype=torch.float64) / error_sq
        ranked[str(rank)] = dict(frac_in_top_r=float(frac), nsr_r=float(frac * (width / rank)))
    act_err = (error @ x.T).square().sum(dtype=torch.float64)
    iso_act = error_sq * (x.square().sum(dtype=torch.float64) / width)
    return dict(alpha=float(alpha), rel_err=float((error_sq / ref_sq).sqrt()),
                nsr_act=float(act_err / iso_act.clamp_min(1e-30)), by_rank=ranked)


def _vh_for(x: torch.Tensor, vh: torch.Tensor | None) -> torch.Tensor:
    if vh is not None:
        return vh
    return torch.linalg.svd(x.float(), full_matrices=False).Vh


def _activation_nsr(error: torch.Tensor, x: torch.Tensor) -> float:
    error = error.float()
    x = x.float()
    width = x.size(1)
    error_sq = error.square().sum(dtype=torch.float64).clamp_min(1e-30)
    act_sq = (error @ x.T).square().sum(dtype=torch.float64)
    iso = error_sq * (x.square().sum(dtype=torch.float64) / width)
    return float(act_sq / iso.clamp_min(1e-30))


def _safe_rel(error: torch.Tensor, reference: torch.Tensor) -> float:
    return float(torch.sqrt(error.float().square().sum(dtype=torch.float64) /
                            reference.float().square().sum(dtype=torch.float64).clamp_min(1e-30)))


def _scale_stats(alphas: torch.Tensor, prefix: str) -> dict[str, Any]:
    values = alphas.float().flatten()
    absolute = values.abs().clamp_min(1e-30)
    minimum = float(values.min()) if len(values) else None
    maximum = float(values.max()) if len(values) else None
    ratio = maximum / minimum if minimum is not None and minimum > 0 else None
    logs = absolute.log()
    return {
        f"{prefix}_min": minimum,
        f"{prefix}_max": maximum,
        f"{prefix}_ratio": ratio,
        f"{prefix}_log_std": float(logs.std(unbiased=False)) if len(logs) else 0.0,
        f"{prefix}_mean": float(values.mean()) if len(values) else None,
    }


def _effective_norm_weight(module: torch.nn.Module) -> torch.Tensor:
    """Extract plain Qwen3 RMSNorm or multiplicative/log-gain RMSNorm weights."""
    # RotatedFinalRMSNorm exposes these properties from its wrapped norm.
    if hasattr(module, "base_weight") and hasattr(module, "log_gain"):
        base = getattr(module, "base_weight")
        gain = getattr(module, "log_gain")
        return base.detach().float() * gain.detach().float().clamp(-4.0, 4.0).exp()
    weight = getattr(module, "weight", None)
    if callable(weight):
        weight = weight()
    if weight is None and hasattr(module, "norm"):
        return _effective_norm_weight(module.norm)
    if weight is None:
        raise TypeError(f"Cannot extract RMSNorm weight from {type(module).__name__}")
    return weight.detach().float()


effective_norm_weight = _effective_norm_weight
extract_norm_weight = _effective_norm_weight


@torch.no_grad()
def _head_error_metrics(weight, reference, x, head_dim):
    weight, reference, x = weight.float(), reference.float(), x.float()
    if weight.shape != reference.shape or weight.ndim != 2 or weight.size(0) % head_dim:
        raise ValueError("QK weights must have matching two-dimensional head-aligned shapes")
    heads = weight.size(0) // head_dim
    student = weight.reshape(heads, head_dim, weight.size(1))
    teacher = reference.reshape(heads, head_dim, reference.size(1))
    ref_sq = teacher.square().sum(dim=(1, 2), dtype=torch.float64).clamp_min(1e-30)
    student_norm = student.square().sum(dim=(1, 2), dtype=torch.float64).sqrt().clamp_min(1e-30)
    alpha = (student * teacher).sum(dim=(1, 2), dtype=torch.float64) / ref_sq
    errors = student - alpha.to(student.dtype)[:, None, None] * teacher
    per_nsr = torch.tensor([_activation_nsr(error, x) for error in errors], dtype=torch.float64)
    error_sq = errors.square().sum(dim=(1, 2), dtype=torch.float64)
    per_rel = torch.sqrt(error_sq) / student_norm
    per_rel_ref = torch.sqrt(error_sq / ref_sq)
    stacked = errors.reshape_as(weight)
    result = {
        # These two fields are averages of independently normalized heads and
        # are invariant to positive head rescaling.
        "nsr_act_per_head": float(per_nsr.mean()),
        "nsr_act_per_head_mean": float(per_nsr.mean()),
        "nsr_act_per_head_median": float(per_nsr.median()),
        "nsr_act_per_head_max": float(per_nsr.max()),
        "nsr_act_by_head": [float(value) for value in per_nsr],
        "rel_err_per_head": float(per_rel.mean()),
        "rel_err_per_head_mean": float(per_rel.mean()),
        "rel_err_per_head_median": float(per_rel.median()),
        "rel_err_per_head_max": float(per_rel.max()),
        "rel_err_by_head": [float(value) for value in per_rel],
        "rel_err_per_head_ref_norm": float(per_rel_ref.mean()),
        "rel_err_per_head_ref_norm_mean": float(per_rel_ref.mean()),
        "rel_err_per_head_ref_norm_median": float(per_rel_ref.median()),
        "rel_err_per_head_ref_norm_max": float(per_rel_ref.max()),
        "rel_err_by_head_ref_norm": [float(value) for value in per_rel_ref],
        # Preserve the literal stacked formula requested by the audit.
        "nsr_act_per_head_stacked": _activation_nsr(stacked, x),
        "rel_err_per_head_stacked": _safe_rel(stacked, reference),
    }
    result.update(_scale_stats(alpha, "alpha_h"))
    result["alpha_h"] = [float(value) for value in alpha]
    return result, errors


@torch.no_grad()
def post_norm_metrics(weight, reference, x, gamma_teacher, gamma_student, *, head_dim, eps):
    """Compare normalized Q/K heads, including pure-unit and effective-gain forms."""
    weight, reference, x = weight.float(), reference.float(), x.float()
    heads = weight.size(0) // head_dim
    y_student = (x @ weight.T).view(-1, heads, head_dim)
    y_teacher = (x @ reference.T).view(-1, heads, head_dim)
    if not isinstance(gamma_teacher, torch.Tensor):
        gamma_teacher = _effective_norm_weight(gamma_teacher)
    if not isinstance(gamma_student, torch.Tensor):
        gamma_student = _effective_norm_weight(gamma_student)
    gamma_teacher = gamma_teacher.float().view(1, 1, head_dim)
    gamma_student = gamma_student.float().view(1, 1, head_dim)
    unit_student = y_student * torch.rsqrt(y_student.square().mean(-1, keepdim=True) + eps)
    unit_teacher = y_teacher * torch.rsqrt(y_teacher.square().mean(-1, keepdim=True) + eps)
    normalized_student = unit_student * gamma_student
    normalized_teacher = unit_teacher * gamma_teacher

    def cosine(a, b):
        return float(F.cosine_similarity(a, b, dim=-1, eps=1e-30).mean())

    def relative(a, b):
        return float(torch.linalg.vector_norm(a - b) /
                     torch.linalg.vector_norm(b).clamp_min(1e-30))

    return {
        "post_norm_unit_cos": cosine(unit_student, unit_teacher),
        "post_norm_unit_rel_l2": relative(unit_student, unit_teacher),
        "post_norm_cos": cosine(normalized_student, normalized_teacher),
        "post_norm_rel_l2": relative(normalized_student, normalized_teacher),
    }


@torch.no_grad()
def qk_metrics(weight, reference, x, *, head_dim, gamma_teacher, gamma_student,
               eps, vh=None):
    """Return global-alpha, G2-invariant head, and post-RMSNorm Q/K metrics."""
    global_metrics = subspace_metrics(weight, reference, x, _vh_for(x, vh))
    head_metrics, _ = _head_error_metrics(weight, reference, x, head_dim)
    post_metrics = post_norm_metrics(weight, reference, x, gamma_teacher, gamma_student,
                                     head_dim=head_dim, eps=eps)
    result = dict(global_metrics)
    result.update(head_metrics)
    result.update(post_metrics)
    result["global_alpha"] = global_metrics["alpha"]
    result["global_nsr_act"] = global_metrics["nsr_act"]
    result["global_rel_err"] = global_metrics["rel_err"]
    return result


@torch.no_grad()
def per_column_metrics(weight, reference, x, *, vh=None):
    """Compute G4a-invariant per-column scalar alignment for down_proj."""
    weight, reference, x = weight.float(), reference.float(), x.float()
    if weight.shape != reference.shape or weight.ndim != 2:
        raise ValueError("down_proj weights must have matching two-dimensional shapes")
    ref_sq = reference.square().sum(dim=0, dtype=torch.float64).clamp_min(1e-30)
    alpha = (weight * reference).sum(dim=0, dtype=torch.float64) / ref_sq
    errors = weight - reference * alpha.to(weight.dtype)[None, :]
    # With only column j retained, E_col @ X.T is the outer product of
    # E[:, j] and X[:, j]. This form avoids allocating a d_model x d_ff
    # zero-filled matrix for every one of the 11,008 SwiGLU channels.
    error_sq = errors.square().sum(dim=0, dtype=torch.float64)
    x_sq = x.square().sum(dtype=torch.float64).clamp_min(1e-30)
    per_nsr = x.square().sum(dim=0, dtype=torch.float64) * (x.size(1) / x_sq)
    per_nsr = torch.where(error_sq > ref_sq * 1e-12, per_nsr, torch.zeros_like(per_nsr))
    per_rel = torch.sqrt(errors.square().sum(dim=0, dtype=torch.float64) / ref_sq)
    result = {
        "nsr_act_per_col": float(per_nsr.mean()),
        "nsr_act_per_col_mean": float(per_nsr.mean()),
        "nsr_act_per_col_median": float(per_nsr.median()),
        "nsr_act_per_col_max": float(per_nsr.max()),
        "rel_err_per_col": float(per_rel.mean()),
        "rel_err_per_col_mean": float(per_rel.mean()),
        "rel_err_per_col_median": float(per_rel.median()),
        "rel_err_per_col_max": float(per_rel.max()),
        "nsr_act_per_col_stacked": _activation_nsr(errors, x),
        "rel_err_per_col_stacked": _safe_rel(errors, reference),
    }
    result.update(_scale_stats(alpha, "alpha_j"))
    return result


def _row_scalars(weight, reference):
    denom = reference.square().sum(dim=1, dtype=torch.float64).clamp_min(1e-30)
    return (weight * reference).sum(dim=1, dtype=torch.float64) / denom


def _column_scalars(weight, reference):
    denom = reference.square().sum(dim=0, dtype=torch.float64).clamp_min(1e-30)
    return (weight * reference).sum(dim=0, dtype=torch.float64) / denom


def _g4a_stats(up_student, up_teacher, down_student, down_teacher):
    up_alpha = _row_scalars(up_student.float(), up_teacher.float())
    down_alpha = _column_scalars(down_student.float(), down_teacher.float())
    log_up, log_down = up_alpha.abs().clamp_min(1e-30).log(), down_alpha.abs().clamp_min(1e-30).log()
    log_product = log_up + log_down
    return {
        "up_scale_mean": float(up_alpha.mean()),
        "down_scale_mean": float(down_alpha.mean()),
        "up_times_down_product": float((up_alpha * down_alpha).mean()),
        "alpha_up_col_vs_down_col": {
            "mean_log_product": float(log_product.mean()),
            "std_log_product": float(log_product.std(unbiased=False)),
            "up_log_std": float(log_up.std(unbiased=False)),
            "down_log_std": float(log_down.std(unbiased=False)),
        },
    }


@torch.no_grad()
def mlp_branch_metrics(u_teacher, gate_teacher, up_teacher, down_teacher,
                       u_student, gate_student, up_student, down_student, *,
                       quarot=False, fwht: Callable[[torch.Tensor], torch.Tensor] | None = None):
    """Compare complete SwiGLU residual branches after basis alignment."""
    u_teacher = u_teacher.float()
    u_student = u_student.float()
    gate_teacher, up_teacher, down_teacher = (tensor.float() for tensor in
                                               (gate_teacher, up_teacher, down_teacher))
    gate_student, up_student, down_student = (tensor.float() for tensor in
                                               (gate_student, up_student, down_student))
    branch_teacher = (F.silu(u_teacher @ gate_teacher.T) * (u_teacher @ up_teacher.T)) @ down_teacher.T
    branch_student = (F.silu(u_student @ gate_student.T) * (u_student @ up_student.T)) @ down_student.T
    if quarot:
        if fwht is None:
            raise ValueError("A FWHT function is required for a rotated candidate")
        branch_student = fwht(branch_student.float()).float()
    beta_den = branch_teacher.square().sum(dtype=torch.float64).clamp_min(1e-30)
    beta = (branch_student * branch_teacher).sum(dtype=torch.float64) / beta_den
    aligned = branch_student - beta.to(branch_student.dtype) * branch_teacher
    token_cos = F.cosine_similarity(branch_student, branch_teacher, dim=-1, eps=1e-30)
    result = {
        "mlp_branch_cos": float(token_cos.mean()),
        "mlp_branch_scale_aligned_rel_l2": float(torch.linalg.vector_norm(aligned) /
                                                  torch.linalg.vector_norm(branch_student).clamp_min(1e-30)),
        "mlp_branch_scale_aligned_rel_l2_ref_norm": float(
            torch.linalg.vector_norm(aligned) /
            torch.linalg.vector_norm(branch_teacher).clamp_min(1e-30)
        ),
        "mlp_branch_alpha": float(beta),
    }
    result.update(_g4a_stats(up_student, up_teacher, down_student, down_teacher))
    return result


def load_bonsai(gguf, path, teacher_path):
    model = gguf.load_bonsai_17b_into_qwen3(path, teacher_path, use_yarn=False, dtype=torch.bfloat16)
    _, infos, data_start = gguf.read_gguf_metadata_and_tensors(path)
    names = {projection: name for name, projection in gguf.PROJECTIONS.items()}

    def exact_weight(projection):
        name = "token_embd.weight"
        if projection != "lm_head":
            layer, suffix = projection.split(".", 3)[2:]
            name = f"blk.{layer}.{names[suffix]}.weight"
        with path.open("rb") as stream:
            return gguf.dequantize_gguf_tensor(stream, data_start, infos[name])

    return model, dict(gguf=str(path), quarot=False, use_yarn=False), exact_weight


def load_student(baseline, path, teacher_path):
    model, info = baseline.restore_checkpoint_student(
        path, teacher_path, max_vocab_size=VOCAB_SIZE, hard_eval=True,
    )
    return model, dict(checkpoint=str(path), **info), None


def _load_baseline(lab, gguf, quarot):
    """Load the bundled training and checkpoint helpers."""
    import run_wave23_gird as baseline

    return baseline


def _model_weight(model, path, lab=None, exact_weight=None):
    if exact_weight is not None:
        return exact_weight(path).float().cpu()
    module = model.get_submodule(path)
    if lab is not None and hasattr(module, "effective_weight"):
        return module.effective_weight(dtype=torch.float32).detach().float().cpu()
    if hasattr(module, "effective_weight"):
        return module.effective_weight(dtype=torch.float32).detach().float().cpu()
    return module.weight.detach().float().cpu()


def _write_json(path: Path, report: dict[str, Any]) -> None:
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


write_json = _write_json


def _layer_paths(layer):
    root = f"model.layers.{layer}"
    return {
        "q_proj": f"{root}.self_attn.q_proj",
        "k_proj": f"{root}.self_attn.k_proj",
        "q_norm": f"{root}.self_attn.q_norm",
        "k_norm": f"{root}.self_attn.k_norm",
        "gate_proj": f"{root}.mlp.gate_proj",
        "up_proj": f"{root}.mlp.up_proj",
        "down_proj": f"{root}.mlp.down_proj",
    }


@torch.no_grad()
def _teacher_weights(model, layers):
    weights = {}
    for layer in layers:
        names = _layer_paths(layer)
        weights[layer] = {
            key: _model_weight(model, path)
            for key, path in names.items()
            if key not in ("q_norm", "k_norm")
        }
        weights[layer]["q_norm"] = _effective_norm_weight(
            model.get_submodule(names["q_norm"]),
        ).cpu()
        weights[layer]["k_norm"] = _effective_norm_weight(
            model.get_submodule(names["k_norm"]),
        ).cpu()
    return weights


@torch.no_grad()
def _teacher_frame(lab, model, rows, indices, layers, *, device, batch_size,
                   weights_override=None):
    paths = []
    for layer in layers:
        names = _layer_paths(layer)
        paths.extend((names["q_proj"], names["gate_proj"], names["down_proj"]))
    activations = activation_samples(lab, model, rows, paths, indices, device=device, batch_size=batch_size)
    frame = {"activations": {}, "weights": {}, "vh": {}}
    for layer in layers:
        names = _layer_paths(layer)
        frame["activations"][layer] = {
            "u_attn": activations[names["q_proj"]],
            "u_mlp": activations[names["gate_proj"]],
            "z_mlp": activations[names["down_proj"]],
        }
        frame["weights"][layer] = (
            weights_override[layer] if weights_override is not None
            else _teacher_weights(model, (layer,))[layer]
        )
        for name in ("u_attn", "z_mlp"):
            x = frame["activations"][layer][name]
            frame["vh"].setdefault(layer, {})[name] = _vh_for(x, None)[:max(NSR_RANKS)].contiguous()
    return frame


def _candidate_metrics(label, model, exact_weight, lab, quarot, frame, unrot_frame,
                       layer, config, eps, fwht):
    names = _layer_paths(layer)
    reference = frame["weights"][layer]
    candidate = {
        key: _model_weight(model, path, lab=lab, exact_weight=exact_weight)
        for key, path in names.items()
        if key not in ("q_norm", "k_norm")
    }
    candidate["q_norm"] = (_effective_norm_weight(model.get_submodule(names["q_norm"])).cpu()
                           if model is not None else reference["q_norm"])
    candidate["k_norm"] = (_effective_norm_weight(model.get_submodule(names["k_norm"])).cpu()
                           if model is not None else reference["k_norm"])
    x = frame["activations"][layer]
    qk = {
        "q_proj": qk_metrics(candidate["q_proj"], reference["q_proj"], x["u_attn"],
                              head_dim=int(config.head_dim), gamma_teacher=reference["q_norm"],
                              gamma_student=candidate["q_norm"], eps=eps,
                              vh=frame["vh"][layer]["u_attn"]),
        "k_proj": qk_metrics(candidate["k_proj"], reference["k_proj"], x["u_attn"],
                              head_dim=int(config.head_dim), gamma_teacher=reference["k_norm"],
                              gamma_student=candidate["k_norm"], eps=eps,
                              vh=frame["vh"][layer]["u_attn"]),
    }
    down = dict(subspace_metrics(candidate["down_proj"], reference["down_proj"], x["z_mlp"],
                                 frame["vh"][layer]["z_mlp"]))
    down.update(per_column_metrics(candidate["down_proj"], reference["down_proj"], x["z_mlp"],
                                   vh=frame["vh"][layer]["z_mlp"]))
    teacher_unrot = unrot_frame["weights"][layer]
    student_x = frame["activations"][layer]["u_mlp"]
    branch = mlp_branch_metrics(
        unrot_frame["activations"][layer]["u_mlp"], teacher_unrot["gate_proj"],
        teacher_unrot["up_proj"], teacher_unrot["down_proj"], student_x,
        candidate["gate_proj"], candidate["up_proj"], candidate["down_proj"],
        quarot=quarot, fwht=fwht,
    )
    return {"q_proj": qk["q_proj"], "k_proj": qk["k_proj"], "down_proj": down,
            "mlp_branch": branch, "label": label, "quarot": bool(quarot)}


@torch.no_grad()
def measure(args):
    """Run the full checkpoint audit."""
    torch.set_num_threads(args.threads)
    lab, gguf, quarot_module = load_lab_stack()
    baseline = _load_baseline(lab, gguf, quarot_module)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    windows = baseline.read_eval_windows(
        args.eval_splits, seq_len=512, per_domain=32,
        vocab_size=torch.iinfo(torch.int64).max, domains=("c4_val",),
    )
    c4 = windows["c4_val"].masked_fill(windows["c4_val"] >= VOCAB_SIZE, 0)
    count = min(args.max_tokens, c4.size(0) * (c4.size(1) - 1))
    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(c4.size(0) * (c4.size(1) - 1), generator=rng)[:count].sort().values
    teacher = baseline.Qwen3ForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True,
    ).eval().to(device)
    layers = tuple(sorted(set(args.layers)))
    unrot = _teacher_frame(lab, teacher, c4, indices, layers, device=device,
                           batch_size=args.eval_batch_size)
    teacher.float()
    lab.apply_quarot_r1(teacher, inplace=True, wrap_final_norm=False,
                        include_v_o_head_hadamard=True)
    rotated_weights = _teacher_weights(teacher, layers)
    teacher.bfloat16()
    rot = _teacher_frame(lab, teacher, c4, indices, layers, device=device,
                         batch_size=args.eval_batch_size, weights_override=rotated_weights)
    eps = float(getattr(teacher.config, "rms_norm_eps", 1e-6))
    config = teacher.config
    fwht = quarot_module.fwht
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    candidate_specs: dict[str, tuple[str, Any]] = {}
    if not args.skip_rtn:
        candidate_specs["rtn_unrot"] = ("rtn", False)
        candidate_specs["rtn_rot"] = ("rtn", True)
    if args.bonsai_gguf is not None:
        candidate_specs["bonsai"] = ("bonsai", args.bonsai_gguf)
    for label, path in args.student:
        candidate_specs[label] = ("student", path)

    report: dict[str, Any] = {
        "settings": {
            "teacher": str(args.teacher), "eval_splits": str(args.eval_splits),
            "device": str(device), "threads": args.threads, "layers": list(layers),
            "max_tokens": args.max_tokens, "eval_batch_size": args.eval_batch_size,
            "seed": args.seed, "skip_rtn": args.skip_rtn,
        },
        "activation_protocol": {
            "split": "c4_val", "sequences": int(c4.size(0)), "seq_len": int(c4.size(1)),
            "sample_tokens": int(count), "seed": args.seed,
            "masked_context_ids": int((windows["c4_val"] >= VOCAB_SIZE).sum()),
            "mask_value": 0, "rms_norm_eps": eps,
        },
        "layers": {},
    }
    for layer in layers:
        report["layers"][str(layer)] = {"candidates": {}}
    report["models"] = {}
    for label, (kind, payload) in candidate_specs.items():
        if kind == "rtn":
            model = None
            is_rot = bool(payload)
            info = {"quarot": is_rot, "rtn": True}
            exact = None
        elif kind == "bonsai":
            model, info, exact = load_bonsai(gguf, payload, args.teacher)
            is_rot = bool(info.get("quarot", False))
        else:
            model, info, exact = load_student(baseline, payload, args.teacher)
            is_rot = bool(info.get("quarot", False))
        frame = rot if is_rot else unrot
        for layer in layers:
            if model is None:
                def exact_weight(path, reference=None, *, _frame=frame, _layer=layer):
                    key = path.rsplit(".", 1)[-1]
                    return q10_rtn(_frame["weights"][_layer][key], lab=lab)
                exact_for_call = exact_weight
            else:
                exact_for_call = exact
            report["layers"][str(layer)]["candidates"][label] = _candidate_metrics(
                label, model, exact_for_call, lab, is_rot, frame, unrot, layer,
                config, eps, fwht,
            )
        report["models"][label] = info
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def _layer_list(value):
    try:
        layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated nonnegative layer indices") from exc
    if not layers or min(layers) < 0:
        raise argparse.ArgumentTypeError("Layer indices must be nonnegative")
    return layers


def _student_spec(value):
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or label != label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Expected --student LABEL=PATH")
    if label in {"teacher", "bonsai", "rtn_unrot", "rtn_rot"}:
        raise argparse.ArgumentTypeError(f"{label!r} is a reserved model label")
    return label, Path(path)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--student", type=_student_spec, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=_positive_int, default=16)
    parser.add_argument("--layers", type=_layer_list, default=(0, 14, 27))
    parser.add_argument("--max-tokens", type=_positive_int, default=4096)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-rtn", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.student]
    if len(labels) != len(set(labels)):
        parser.error("--student labels must be unique")
    if not args.self_test:
        if args.teacher is None or args.eval_splits is None or args.output is None:
            parser.error("--teacher, --eval-splits and --output are required")
        if not args.bonsai_gguf and not args.student and args.skip_rtn:
            parser.error("at least one candidate is required")
    return args


@torch.no_grad()
def self_test():
    """Run finite synthetic checks without loading a checkpoint."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(19)
        h, d, width, ff, n = 4, 8, 16, 32, 96
        x = torch.randn(n, width)
        z = torch.randn(n, ff)
        teacher_q = torch.randn(h * d, width)
        student_q = teacher_q + 0.03 * torch.randn_like(teacher_q)
        teacher_down = torch.randn(width, ff)
        student_down = teacher_down + 0.03 * torch.randn_like(teacher_down)
        vh = _vh_for(x, None)
        ours = subspace_metrics(student_q, teacher_q, x, vh)
        try:
            from diag_mr8_cus import subspace_metrics as mr8_metrics
        except ImportError:
            mr8_metrics = None
        if mr8_metrics is not None:
            reference = mr8_metrics(student_q, teacher_q, x, vh)
            assert abs(ours["nsr_act"] - reference["nsr_act"]) < 1e-10
            assert abs(ours["rel_err"] - reference["rel_err"]) < 1e-10

        class LogGain:
            def __init__(self):
                self.base_weight = torch.tensor([1.0, 2.0, 3.0])
                self.log_gain = torch.tensor([0.0, 0.2, -0.3])

        extracted = effective_norm_weight(LogGain())
        expected = torch.tensor([1.0, 2.0 * math.exp(0.2), 3.0 * math.exp(-0.3)])
        torch.testing.assert_close(extracted, expected)
        gamma = torch.ones(d)
        q = qk_metrics(teacher_q, teacher_q, x, head_dim=d, gamma_teacher=gamma,
                       gamma_student=gamma, eps=0.0, vh=vh)
        assert q["global_nsr_act"] == 0.0
        assert q["post_norm_unit_cos"] > 0.999999
        col = per_column_metrics(student_down, teacher_down, z)
        gate = torch.randn(ff, width)
        up = torch.randn(ff, width)
        branch = mlp_branch_metrics(x, gate, up, teacher_down, x, gate, up, teacher_down)
        summary = {"global_nsr_act": ours["nsr_act"], "post_norm_unit_cos": q["post_norm_unit_cos"],
                   "down_nsr_act_per_col": col["nsr_act_per_col"],
                   "mlp_branch_cos": branch["mlp_branch_cos"]}
        json.dumps(summary, allow_nan=False)
    finally:
        torch.set_num_threads(threads)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    print("diag_gauge_nsr self-test passed")
    return summary


def _print_table(report):
    print("layer  candidate       q_global_nsr  q_head_nsr  down_global_nsr  down_col_nsr  mlp_cos")
    for layer, data in report["layers"].items():
        for label, candidate in data["candidates"].items():
            print(f"{layer:>5}  {label:<15} {candidate['q_proj']['global_nsr_act']:>12.5f} "
                  f"{candidate['q_proj']['nsr_act_per_head']:>11.5f} "
                  f"{candidate['down_proj']['nsr_act']:>15.5f} "
                  f"{candidate['down_proj']['nsr_act_per_col']:>12.5f} "
                  f"{candidate['mlp_branch']['mlp_branch_cos']:>7.5f}")


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return
    torch.set_num_threads(args.threads)
    report = measure(args)
    _write_json(args.output, report)
    _print_table(report)
    print(args.output)


if __name__ == "__main__":
    main()
