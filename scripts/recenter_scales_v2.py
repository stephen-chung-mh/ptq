#!/usr/bin/env python3
"""Re-center Q1_0 scales and audit FP16 range and residual-stream gauges."""

import argparse
import copy
import io
import json
import math
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from torch.nn import functional as F


VOCAB_MODULES = ("lm_head", "model.embed_tokens")
FINAL_NORM_MODULES = ("model.norm.norm", "model.norm")
L0_INPUT_NORM_MODULES = ("model.layers.0.input_layernorm.norm", "model.layers.0.input_layernorm")
PAIRS = ((".phi", ".s0"), (".log_gain", ".base_weight"))
RESIDUAL_WRITERS = (".self_attn.o_proj.s0", ".mlp.down_proj.s0")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FP16_MIN_NORMAL = 6.103515625e-5
FP16_MAX = 65504.0
QUANTILE_LIMIT = 10_000_000
SCALE_QUANTILES = {"p001": 0.001, "p01": 0.01, "p05": 0.05, "p10": 0.10,
                   "p25": 0.25, "p50": 0.50, "p90": 0.90, "p99": 0.99}


def effective(base, log_scale):
    return base * log_scale.clamp(-4.0, 4.0).exp()


def same_view(first, second):
    return (first.dtype == second.dtype and first.shape == second.shape
            and first.stride() == second.stride() and first.data_ptr() == second.data_ptr())


def vocab_views_tied(state, suffix):
    head, embed = (state.get(module + suffix) for module in VOCAB_MODULES)
    return head is not None and embed is not None and same_view(head, embed)


def max_relative_diff(before, after):
    if torch.equal(before, after):
        return 0.0
    before = before.double()
    denominator = before.abs().clamp_min(torch.finfo(torch.float64).tiny)
    return ((after.double() - before).abs() / denominator).amax().item()


def clamped_fractions(tensors):
    count = below = above = 0
    for tensor in tensors:
        count += tensor.numel()
        below += (tensor <= -4.0).sum().item()
        above += (tensor >= 4.0).sum().item()
    return {"count": count, "le_neg4": below / count if count else 0.0,
            "ge_pos4": above / count if count else 0.0}


def strided_sample(values):
    values = values.reshape(-1)
    return values[::max(1, math.ceil(values.numel() / QUANTILE_LIMIT))]


def quantiles(values, probabilities):
    sample = strided_sample(values)
    if sample.dtype not in (torch.float32, torch.float64):
        sample = sample.float()
    levels = sample.new_tensor(list(probabilities.values()))
    return dict(zip(probabilities, torch.quantile(sample, levels).tolist(), strict=True))


def subnormal_count(scales):
    return ((scales > 0) & (scales < FP16_MIN_NORMAL)).sum().item()


def fp16_tallies(scales, half):
    return {
        "frac_subnormal": subnormal_count(scales),
        "frac_zero_fp16": (half == 0).sum().item(),
        "frac_overflow_fp16": (scales > FP16_MAX).sum().item(),
    }


def lm_head_fp16(scales):
    half = scales.half()
    stats = {
        "min": scales.min().item(),
        "max": scales.max().item(),
        "mean": scales.mean(dtype=torch.float64).item(),
        **quantiles(scales, SCALE_QUANTILES),
        **{key: count / scales.numel() for key, count in fp16_tallies(scales, half).items()},
    }
    original = scales.double()
    denominator = original.abs().clamp_min(torch.finfo(torch.float64).tiny)
    error = (half.double() - original).abs() / denominator
    finite_errors = torch.isfinite(error).all().item()
    stats["fp16_rel_err_mean"] = error.mean().item() if finite_errors else None
    stats["fp16_rel_err_max"] = error.max().item() if finite_errors else None
    # An infinite interpolation endpoint makes the percentile unrepresentable in JSON.
    sample = strided_sample(error)
    if torch.isfinite(sample).all().item():
        stats["fp16_rel_err_p99"] = quantiles(sample, {"p99": 0.99})["p99"]
    else:
        ordered = sample.sort().values
        rank = 0.99 * (ordered.numel() - 1)
        lower, upper = ordered[math.floor(rank)].item(), ordered[math.ceil(rank)].item()
        stats["fp16_rel_err_p99"] = (
            lower + (rank - math.floor(rank)) * (upper - lower) if math.isfinite(upper) else None
        )
    return stats


def h0_rmsnorm(scales, phi, eps):
    token_count = scales.shape[0]
    rows = scales.reshape(token_count, -1)
    phi_rows = phi.reshape(token_count, -1)
    ms = rows.double().square().mean(dim=1)
    att = (ms / (ms + eps)).nan_to_num(nan=0.0).sqrt()
    buckets = []
    for start, limit in ((0, 1000), (1000, 10000), (10000, 50000),
                         (50000, 100000), (100000, token_count)):
        stop = min(limit, token_count)
        if start >= stop:
            continue
        selected = rows[start:stop]
        buckets.append({
            "start": start, "stop": stop,
            "s_p50": quantiles(selected, {"p50": 0.5})["p50"],
            "ms_p50": quantiles(ms[start:stop], {"p50": 0.5})["p50"],
            "att_p50": quantiles(att[start:stop], {"p50": 0.5})["p50"],
            "frac_subnormal": subnormal_count(selected) / selected.numel(),
            "phi_le_neg4": clamped_fractions((phi_rows[start:stop],))["le_neg4"],
        })
    return {
        "num_tokens": token_count,
        "rms_norm_eps": eps,
        "frac_below_eps": (ms < eps).sum().item() / token_count,
        "ms": {**quantiles(ms, {"p01": 0.01, "p10": 0.10, "p50": 0.5, "p90": 0.90}),
               "max": ms.max().item()},
        "att": {**quantiles(att, {"p01": 0.01, "p05": 0.05, "p10": 0.10, "p50": 0.5, "p90": 0.90}),
                "max": att.max().item()},
        "buckets": buckets,
    }


def is_body_phi(key):
    return key.endswith(".phi") and not key.startswith(("lm_head.", "model.embed_tokens."))


@torch.no_grad()
def audit_state(state, final_norm, rms_norm_eps=1e-6):
    if not math.isfinite(rms_norm_eps) or rms_norm_eps < 0:
        raise ValueError("--rms-norm-eps must be finite and nonnegative")

    phi = state.get("lm_head.phi")
    vocab = state.get("lm_head.s0")
    head_fp16 = h0 = None
    if phi is not None and vocab is not None and vocab.numel():
        scales = effective(vocab, phi)
        head_fp16 = lm_head_fp16(scales)
        h0 = h0_rmsnorm(scales, phi, rms_norm_eps)

    norm_stats = None
    if final_norm is not None:
        gain = state[final_norm + ".log_gain"]
        weight = effective(state[final_norm + ".base_weight"], gain).double()
        norm_stats = {
            "key": final_norm, "rms": weight.square().mean().sqrt().item(),
            "min": weight.min().item(), "max": weight.max().item(),
            "log_gain_p50": quantiles(gain, {"p50": 0.5})["p50"],
        }

    body_count = 0
    body_min, body_max = math.inf, -math.inf
    body_tallies = dict(frac_subnormal=0, frac_zero_fp16=0, frac_overflow_fp16=0)
    projection_tallies = {}
    skip = dict(lm_head_scale_mean=head_fp16["mean"] if head_fp16 else None,
                l0_o_proj_scale_mean=None, l0_down_proj_scale_mean=None, ratio_lm_to_l0_o=None)
    for key, logs in state.items():
        if not is_body_phi(key):
            continue
        module = key.removesuffix(".phi")
        base = state.get(module + ".s0")
        if base is None or not base.numel():
            continue
        scales = effective(base, logs)
        count = scales.numel()
        tallies = fp16_tallies(scales, scales.half())
        total = scales.sum(dtype=torch.float64).item()
        body_count += count
        body_min = min(body_min, scales.min().item())
        body_max = max(body_max, scales.max().item())
        for metric, n in tallies.items():
            body_tallies[metric] += n

        projection = module.rsplit(".", 1)[-1]
        if projection in PROJECTIONS:
            tally = projection_tallies.setdefault(projection, {"count": 0, "sum": 0.0, "subnormal": 0})
            tally["count"] += count
            tally["sum"] += total
            tally["subnormal"] += tallies["frac_subnormal"]
        if module == "model.layers.0.self_attn.o_proj":
            skip["l0_o_proj_scale_mean"] = total / count
        if module == "model.layers.0.mlp.down_proj":
            skip["l0_down_proj_scale_mean"] = total / count

    if skip["lm_head_scale_mean"] is not None and skip["l0_o_proj_scale_mean"]:
        skip["ratio_lm_to_l0_o"] = skip["lm_head_scale_mean"] / skip["l0_o_proj_scale_mean"]
    body_fp16 = {
        "min": body_min if body_count else None,
        "max": body_max if body_count else None,
        **{key: count / body_count if body_count else None for key, count in body_tallies.items()},
    }
    return {
        "lm_head_scale_mean": skip["lm_head_scale_mean"],
        "final_norm_rms": norm_stats["rms"] if norm_stats else None,
        "clamped_fractions": {
            "phi": clamped_fractions(t for key, t in state.items() if key.endswith(".phi")),
            "lm_head.phi": clamped_fractions((phi,) if phi is not None else ()),
            "body_phi": clamped_fractions(t for key, t in state.items() if is_body_phi(key)),
            "log_gain": clamped_fractions(t for key, t in state.items() if key.endswith(".log_gain")),
        },
        "lm_head_fp16": head_fp16,
        "body_fp16": body_fp16,
        "h0_rmsnorm": h0,
        "final_norm": norm_stats,
        "l0_skip_ratio": skip,
        "per_projection_summary": {
            projection: {"mean_s_eff": tally["sum"] / tally["count"],
                         "frac_subnormal": tally["subnormal"] / tally["count"]}
            for projection, tally in projection_tallies.items()
        },
    }


@torch.no_grad()
def recenter_checkpoint(checkpoint, *, scope="all", vocab_gauge_shift=None,
                        cascade_residual_gauge=None, rms_norm_eps=1e-6, keep_optimizer_state=False,
                        compensate_l0_norm=False):
    """Return a checkpoint and audit without mutating the input tensors."""
    if compensate_l0_norm and cascade_residual_gauge is None:
        raise ValueError("--compensate-l0-norm requires --cascade-residual-gauge")
    source = checkpoint["state_dict"]
    state = copy.copy(source)
    final_norm = next((name for name in FINAL_NORM_MODULES
                       if name + ".base_weight" in state and name + ".log_gain" in state), None)
    if scope not in ("all", "vocab_and_norms", "clamped_only"):
        raise ValueError(f"Unknown re-centering scope {scope}")
    if vocab_gauge_shift is not None and not math.isfinite(vocab_gauge_shift):
        raise ValueError("--vocab-gauge-shift must be finite")
    if cascade_residual_gauge is not None:
        if not math.isfinite(cascade_residual_gauge) or cascade_residual_gauge <= 0:
            raise ValueError("--cascade-residual-gauge must be finite and greater than zero")
        if vocab_gauge_shift is not None:
            raise ValueError("Use only one gauge option")

    tied_scale = vocab_views_tied(source, ".s0")
    tied_phi = vocab_views_tied(source, ".phi")
    tied_vocab = tied_scale and tied_phi
    gauge_factors = {}
    final_norm_key = None
    residual_keys = []
    gauge_option = "--vocab-gauge-shift"
    if vocab_gauge_shift or cascade_residual_gauge is not None:
        if final_norm is None or any(name + suffix not in state for name in VOCAB_MODULES
                                     for suffix in (".s0", ".phi")):
            raise ValueError("Gauge shifts require both vocabulary scale pairs and a final norm pair")
        final_norm_key = final_norm + ".base_weight"
        if cascade_residual_gauge is not None:
            gauge_option = "--cascade-residual-gauge"
            if not tied_vocab:
                raise ValueError(f"{gauge_option} requires tied vocabulary scale and phi views")
            vocab_factor = cascade_residual_gauge
            norm_factor = vocab_factor
            residual_keys = [key for key in state if key.startswith("model.layers.")
                             and key.endswith(RESIDUAL_WRITERS)]
            for key in residual_keys:
                if key.removesuffix(".s0") + ".phi" not in state:
                    raise ValueError(f"Missing phi partner for {key}")
        else:
            try:
                vocab_factor = math.exp(vocab_gauge_shift)
                norm_factor = math.exp(-vocab_gauge_shift)
            except OverflowError:
                raise ValueError("--vocab-gauge-shift is too large") from None
        if not math.isfinite(norm_factor) or not norm_factor:
            raise ValueError(f"{gauge_option} exceeds the range of the final norm factor")
        gauge_factors = dict.fromkeys((*residual_keys, *(name + ".s0" for name in VOCAB_MODULES)), vocab_factor)
        gauge_factors[final_norm_key] = norm_factor

    recentered = {}
    max_scale_diff = max_recenter_diff = 0.0
    for param_suffix, base_suffix in PAIRS:
        for param_key, param in source.items():
            if not param_key.endswith(param_suffix):
                continue
            module = param_key[:-len(param_suffix)]
            base_key = module + base_suffix
            if base_key not in source:
                continue
            if tied_vocab and module == "model.embed_tokens" and param_suffix == ".phi":
                continue
            base = source[base_key]
            selected = (
                scope == "all"
                or (scope == "vocab_and_norms" and
                    (param_suffix == ".log_gain" or module in VOCAB_MODULES))
                or (scope == "clamped_only" and (param.abs() >= 3.5).any().item())
            )
            factor = gauge_factors.get(base_key)
            if not selected and factor is None:
                continue
            if not base.is_floating_point() or not param.is_floating_point() or base.shape != param.shape:
                raise ValueError(f"{base_key} and {param_key} must be floating tensors with matching shapes")

            before = effective(base, param)
            if selected:
                base = before.to(base.dtype)
                param = torch.zeros_like(param)
                recentered[param_key] = param.numel()
            centered = effective(base, param)
            recenter_diff = max_relative_diff(before, centered)
            if not math.isfinite(recenter_diff) or not torch.isfinite(centered).all().item():
                raise ValueError(f"{base_key} has non-finite effective values")
            if recenter_diff:
                raise ValueError(f"Cannot re-center {base_key} exactly in {base.dtype}")
            max_recenter_diff = max(max_recenter_diff, recenter_diff)

            shifted = centered
            if factor is not None:
                if cascade_residual_gauge is not None and base_key == final_norm_key:
                    base = base / factor
                else:
                    base = base * factor
                shifted = effective(base, param)
                if not torch.isfinite(shifted).all().item() or ((shifted == 0) & (centered != 0)).any().item():
                    raise ValueError(f"{gauge_option} exceeds the range of {base_key}")
            if param_suffix == ".phi":
                max_scale_diff = max(max_scale_diff, max_relative_diff(before, shifted))
            state[base_key] = base
            state[param_key] = param

    if tied_vocab:
        # A state_dict saves the shared module under both names.
        for suffix in (".s0", ".phi"):
            state["model.embed_tokens" + suffix] = state["lm_head" + suffix]
        if "lm_head.phi" in recentered:
            recentered["model.embed_tokens.phi"] = recentered["lm_head.phi"]
    post_tied = all(vocab_views_tied(state, suffix) for suffix in (".s0", ".phi"))
    if tied_vocab and not post_tied:
        raise ValueError("The transformed vocabulary lost its tied views")

    result = copy.copy(checkpoint)
    result["state_dict"] = state
    if keep_optimizer_state:
        print("Warning: keeping optimizer state from the previous scale coordinates.", file=sys.stderr)
    else:
        result.pop("optimizer_state", None)

    pre_audit = audit_state(source, final_norm, rms_norm_eps)
    post_audit = audit_state(state, final_norm, rms_norm_eps)
    audit = {
        "scope": scope,
        "vocab_gauge_shift": vocab_gauge_shift if vocab_gauge_shift is not None else 0.0,
        "cascade_residual_gauge": cascade_residual_gauge,
        "n_residual_writers_scaled": len(residual_keys),
        "tied_vocab_views": {"pre": tied_vocab, "post": post_tied},
        "optimizer_state_kept": result.get("optimizer_state") is not None,
        "recentered": {suffix[1:]: sum(count for key, count in recentered.items() if key.endswith(suffix))
                       for suffix, _ in PAIRS},
        "max_effective_scale_relative_diff": max_scale_diff,
        "max_recenter_relative_diff": max_recenter_diff,
        "pre": pre_audit,
        "post": post_audit,
    }
    if compensate_l0_norm:
        att_pre, att_post = ((stats.get("h0_rmsnorm") or {}).get("att", {}).get("p50")
                             for stats in (pre_audit, post_audit))
        if any(att is None or not math.isfinite(att) or att <= 0 for att in (att_pre, att_post)):
            raise ValueError("--compensate-l0-norm requires positive finite h0_rmsnorm att.p50 before and after the cascade")
        ratio = att_pre / att_post
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("--compensate-l0-norm requires a positive finite attenuation ratio")

        l0_norm = next((name for name in L0_INPUT_NORM_MODULES
                        if name + ".base_weight" in state and name + ".log_gain" in state), None)
        if l0_norm is None:
            raise ValueError("--compensate-l0-norm requires layer 0 input norm base_weight and log_gain")
        base_key, param_key = l0_norm + ".base_weight", l0_norm + ".log_gain"
        base, param = state[base_key], state[param_key]
        if not base.is_floating_point() or not param.is_floating_point() or base.shape != param.shape:
            raise ValueError(f"{base_key} and {param_key} must be floating tensors with matching shapes")
        centered = effective(base, param)
        if base is source[base_key]:
            base = base.clone()
        base = base * ratio
        shifted = effective(base, param)
        if not torch.isfinite(shifted).all().item() or ((shifted == 0) & (centered != 0)).any().item():
            raise ValueError(f"--compensate-l0-norm exceeds the range of {base_key}")
        state[base_key] = base
        audit["l0_norm_compensation"] = {"module": l0_norm, "att_p50_pre": att_pre,
                                         "att_p50_post": att_post, "ratio": ratio}
    return result, audit


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used with files saved with" not in str(error):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with stream:
                writer(stream)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def recenter_file(checkpoint, output=None, *, report=None, audit_only=False, compensate_l0_norm=False, **options):
    if output is None and not audit_only:
        raise ValueError("--output is required unless using --audit-only")
    if report is not None and (report.resolve() == checkpoint.resolve()
                               or (output is not None and report.resolve() == output.resolve())):
        raise ValueError("--audit-json must be separate from --input and --output")
    result, audit = recenter_checkpoint(load_checkpoint(checkpoint), compensate_l0_norm=compensate_l0_norm, **options)
    summary = json.dumps(audit, sort_keys=True, allow_nan=False)
    if not audit_only:
        atomic_write(output, lambda stream: torch.save(result, stream))
    if report is not None:
        contents = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"
        atomic_write(report, lambda stream: stream.write(contents.encode("utf-8")))
    return summary


def synthetic_transformer(dtype):
    generator = torch.Generator().manual_seed(91)
    state, signs = {}, {}
    width, groups = 8, 2

    def add_weight(module, out_features):
        shape = (out_features, groups)
        state[module + ".s0"] = torch.rand(shape, generator=generator, dtype=dtype).add_(0.5)
        state[module + ".phi"] = torch.randn(shape, generator=generator, dtype=dtype).mul_(0.2)
        signs[module] = torch.where(torch.rand(out_features, groups, width // groups,
                                               generator=generator) > 0.5, 1, -1)

    def add_norm(module):
        state[module + ".base_weight"] = torch.rand(width, generator=generator, dtype=dtype).add_(0.5)
        state[module + ".log_gain"] = torch.randn(width, generator=generator, dtype=dtype).mul_(0.2)

    add_weight("lm_head", 13)
    state["lm_head.phi"][0, 0] = -4.25
    for suffix in (".s0", ".phi"):
        state["model.embed_tokens" + suffix] = state["lm_head" + suffix]
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add_weight(f"{prefix}.self_attn.{projection}", width)
        for projection in ("gate_proj", "up_proj", "down_proj"):
            add_weight(f"{prefix}.mlp.{projection}", width)
        add_norm(prefix + ".input_layernorm")
        add_norm(prefix + ".post_attention_layernorm")
    add_norm("model.norm.norm")

    def forward(weights):
        def weight(module):
            scale = effective(weights[module + ".s0"], weights[module + ".phi"])
            return (signs[module] * scale.unsqueeze(-1)).flatten(1)

        def norm(hidden, module):
            gain = effective(weights[module + ".base_weight"], weights[module + ".log_gain"])
            return hidden * hidden.square().mean(dim=-1, keepdim=True).rsqrt() * gain

        embed_scales = effective(weights["model.embed_tokens.s0"], weights["model.embed_tokens.phi"])
        embed_weight = (signs["lm_head"] * embed_scales.unsqueeze(-1)).flatten(1)
        hidden = F.embedding(torch.tensor([0, 1, 2, 1]), embed_weight)
        causal_mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
        for layer in range(2):
            prefix = f"model.layers.{layer}"
            x = norm(hidden, prefix + ".input_layernorm")
            q, k, v = (F.linear(x, weight(f"{prefix}.self_attn.{p}_proj")) for p in "qkv")
            attention = (q @ k.T / math.sqrt(width)).masked_fill(causal_mask, -torch.inf).softmax(-1)
            hidden = hidden + F.linear(attention @ v, weight(prefix + ".self_attn.o_proj"))
            x = norm(hidden, prefix + ".post_attention_layernorm")
            gated = F.silu(F.linear(x, weight(prefix + ".mlp.gate_proj")))
            gated = gated * F.linear(x, weight(prefix + ".mlp.up_proj"))
            hidden = hidden + F.linear(gated, weight(prefix + ".mlp.down_proj"))
        return F.linear(norm(hidden, "model.norm.norm"), weight("lm_head"))

    return state, forward


def self_test():
    optimizer = {"state": {0: {"step": torch.tensor(7)}}}
    for dtype in (torch.float32, torch.float64):
        state, forward = synthetic_transformer(dtype)
        checkpoint = {"state_dict": state, "optimizer_state": optimizer, "tokens": 7}
        recentered, audit = recenter_checkpoint(checkpoint)
        assert audit["max_recenter_relative_diff"] == audit["max_effective_scale_relative_diff"] == 0.0
        assert "optimizer_state" not in recentered and recentered["tokens"] == 7
        assert all(vocab_views_tied(recentered["state_dict"], s) for s in (".s0", ".phi"))
        assert torch.equal(forward(state), forward(recentered["state_dict"]))
        with redirect_stderr(io.StringIO()):
            kept, kept_audit = recenter_checkpoint(checkpoint, keep_optimizer_state=True)
        assert kept["optimizer_state"] is optimizer and kept_audit["optimizer_state_kept"]

    factor = 50.0
    cascade, audit = recenter_checkpoint(checkpoint, cascade_residual_gauge=factor, rms_norm_eps=0.0)
    cascade_state = cascade["state_dict"]
    assert audit["n_residual_writers_scaled"] == 4 and audit["cascade_residual_gauge"] == factor
    assert all(vocab_views_tied(cascade_state, s) for s in (".s0", ".phi"))
    before_head = effective(state["lm_head.s0"], state["lm_head.phi"])
    before_norm = effective(state["model.norm.norm.base_weight"], state["model.norm.norm.log_gain"])
    torch.testing.assert_close(cascade_state["lm_head.s0"], before_head * factor, rtol=1e-14, atol=0)
    torch.testing.assert_close(cascade_state["model.norm.norm.base_weight"], before_norm / factor,
                               rtol=1e-14, atol=0)
    cascade_diff = (forward(state) - forward(cascade_state)).abs().max().item()
    assert cascade_diff < 1e-10, cascade_diff

    try:
        recenter_checkpoint(checkpoint, compensate_l0_norm=True)
    except ValueError as error:
        assert str(error) == "--compensate-l0-norm requires --cascade-residual-gauge"
    else:
        raise AssertionError("Expected --compensate-l0-norm to require a cascade gauge")

    tiny_state, _ = synthetic_transformer(torch.float32)
    for suffix, value in ((".s0", 1e-4), (".phi", 0.0)):
        tensor = torch.full_like(tiny_state["lm_head" + suffix], value)
        for module in VOCAB_MODULES:
            tiny_state[module + suffix] = tensor
    l0_norm, plain_norm = L0_INPUT_NORM_MODULES
    for suffix in (".base_weight", ".log_gain"):
        tiny_state[l0_norm + suffix] = tiny_state.pop(plain_norm + suffix)
    base_key, param_key = l0_norm + ".base_weight", l0_norm + ".log_gain"
    source_base = tiny_state[base_key].clone()
    eff_w_pre = effective(tiny_state[base_key], tiny_state[param_key])
    factor, eps = 100.0, 1e-6
    compensated, compensated_audit = recenter_checkpoint(
        {"state_dict": tiny_state}, scope="clamped_only", cascade_residual_gauge=factor,
        rms_norm_eps=eps, compensate_l0_norm=True)
    compensated_state = compensated["state_dict"]
    eff_w_post = effective(compensated_state[base_key], compensated_state[param_key])
    h0 = tiny_state["lm_head.s0"].repeat_interleave(4, dim=-1)
    scaled_h0 = factor * h0
    rms_pre = h0 * (h0.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    rms_post = scaled_h0 * (scaled_h0.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    torch.testing.assert_close(rms_post * eff_w_post, rms_pre * eff_w_pre, rtol=0, atol=1e-6)
    assert torch.equal(tiny_state[base_key], source_base)
    assert all(vocab_views_tied(compensated_state, s) for s in (".s0", ".phi"))
    att_pre = compensated_audit["pre"]["h0_rmsnorm"]["att"]["p50"]
    att_post = compensated_audit["post"]["h0_rmsnorm"]["att"]["p50"]
    assert compensated_audit["l0_norm_compensation"] == {
        "module": l0_norm, "att_p50_pre": att_pre, "att_p50_post": att_post, "ratio": att_pre / att_post}

    shift = 2.0
    shifted, shifted_audit = recenter_checkpoint(checkpoint, scope="vocab_and_norms", vocab_gauge_shift=shift)
    shifted = shifted["state_dict"]
    assert shifted_audit["n_residual_writers_scaled"] == 0
    torch.testing.assert_close(shifted["lm_head.s0"], before_head * math.exp(shift), rtol=1e-14, atol=0)
    torch.testing.assert_close(shifted["model.norm.norm.base_weight"], before_norm * math.exp(-shift),
                               rtol=1e-14, atol=0)
    for key in state:
        if key.endswith(RESIDUAL_WRITERS):
            assert torch.equal(state[key], shifted[key])
            phi_key = key.removesuffix(".s0") + ".phi"
            assert torch.equal(state[phi_key], shifted[phi_key])
    scoped, scoped_audit = recenter_checkpoint(checkpoint, scope="clamped_only")
    assert scoped_audit["max_recenter_relative_diff"] == 0
    assert scoped_audit["recentered"]["phi"] == 2 * state["lm_head.phi"].numel()
    assert torch.equal(scoped["state_dict"]["model.layers.0.mlp.down_proj.phi"],
                       state["model.layers.0.mlp.down_proj.phi"])

    scales = torch.full((1002, 2), 1e-2, dtype=torch.float64)
    scales[:1000] = 1e-5
    phi = torch.zeros_like(scales)
    phi[:1000] = -4
    stats = audit_state({"lm_head.s0": scales / phi.exp(), "lm_head.phi": phi}, None)
    diagnostic = stats["h0_rmsnorm"]
    assert stats["lm_head_fp16"]["frac_subnormal"] == diagnostic["frac_below_eps"] == 1000 / 1002
    expected_att = math.sqrt(1e-10 / (1e-10 + 1e-6))
    assert math.isclose(diagnostic["att"]["p50"], expected_att, rel_tol=1e-12)
    first, second = diagnostic["buckets"]
    assert (first["start"], first["stop"], second["start"], second["stop"]) == (0, 1000, 1000, 1002)
    assert first["phi_le_neg4"] == first["frac_subnormal"] == 1.0
    assert second["phi_le_neg4"] == second["frac_subnormal"] == 0.0
    assert math.isclose(first["ms_p50"], 1e-10, rel_tol=1e-12)
    assert math.isclose(second["att_p50"], math.sqrt(1e-4 / (1e-4 + 1e-6)), rel_tol=1e-12)

    with tempfile.TemporaryDirectory(prefix="recenter-scales-v2-", dir=Path(__file__).resolve().parent) as directory:
        root = Path(directory)
        source, report = root / "input.pt", root / "audit.json"
        torch.save(checkpoint, source)
        with redirect_stdout(io.StringIO()) as stdout:
            main(["--input", str(source), "--audit-json", str(report), "--audit-only"])
        saved_audit = json.loads(report.read_text(encoding="utf-8"))
        assert saved_audit == json.loads(stdout.getvalue())
        assert saved_audit["tied_vocab_views"] == {"pre": True, "post": True}
        assert list(root.glob("*.pt")) == [source]
    print(json.dumps({"self_test": "ok", "cascade_logit_max_abs_diff": cascade_diff}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--checkpoint", dest="checkpoint", type=Path, help="Input .pt checkpoint")
    parser.add_argument("--output", type=Path, help="Output .pt checkpoint")
    parser.add_argument("--audit-json", "--report", dest="report", type=Path, help="JSON audit report")
    parser.add_argument("--scope", choices=("all", "vocab_and_norms", "clamped_only"), default="all")
    gauge = parser.add_mutually_exclusive_group()
    gauge.add_argument("--vocab-gauge-shift", type=float, metavar="LOG_SHIFT",
                       help="Multiply vocabulary and final norm by reciprocal factors")
    gauge.add_argument("--cascade-residual-gauge", type=float, metavar="FACTOR",
                       help="Also scale residual writers by FACTOR")
    parser.add_argument("--compensate-l0-norm", action="store_true",
                        help="Compensate layer 0 input norm for the cascade's median change in attenuation")
    parser.add_argument("--rms-norm-eps", type=float, default=1e-6)
    parser.add_argument("--audit-only", action="store_true", help="Report the proposed transformation without saving a checkpoint")
    parser.add_argument("--keep-optimizer-state", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run the standalone CPU self-test")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return
    if args.checkpoint is None:
        parser.error("--input is required unless using --self-test")
    try:
        print(recenter_file(args.checkpoint, args.output, report=args.report, audit_only=args.audit_only,
                            scope=args.scope, vocab_gauge_shift=args.vocab_gauge_shift,
                            cascade_residual_gauge=args.cascade_residual_gauge, compensate_l0_norm=args.compensate_l0_norm,
                            rms_norm_eps=args.rms_norm_eps, keep_optimizer_state=args.keep_optimizer_state))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
