#!/usr/bin/env python3
"""Compare composed Qwen3 attention probabilities on teacher residual states."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import fmean, median

import torch
from torch.nn import functional as F

if __package__:
    from . import diag_gauge_nsr as gauge
else:
    import diag_gauge_nsr as gauge


SEQ_LEN = 512
METRIC_NAMES = ("kl", "jsd", "tv", "top1_agree")
MEAN_NAMES = ("mean_kl", "mean_jsd", "mean_tv", "top1_agree")


def qwen3_rope(position_ids, *, head_dim, rope_theta):
    """Compute default Qwen3 RoPE in FP32 for position IDs of shape [B, T]."""
    freqs = torch.arange(0, head_dim, 2, device=position_ids.device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** (freqs / head_dim))
    with torch.autocast(position_ids.device.type, enabled=False):
        angles = (inv_freq[None, :, None] @ position_ids[:, None, :].float()).transpose(1, 2)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


def _rms_norm(x, gain, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain.float()


def _apply_rope(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def composed_attention_probs(h, *, gamma_in, W_q, W_k, gamma_q, gamma_k, num_q_heads,
                             num_kv_heads, head_dim, rms_norm_eps, rope_cos, rope_sin):
    """Return probabilities and log probabilities of shape [B, H_q, T, T].

    Residuals have shape [B, T, d_model]. RoPE tensors have shape [B, T, D]
    with an optional singleton batch dimension for shared positions.
    """
    if num_q_heads < 1 or num_kv_heads < 1 or num_q_heads % num_kv_heads:
        raise ValueError("The query head count must be a positive multiple of the KV head count")
    batch, length, _ = h.shape
    with torch.autocast(h.device.type, enabled=False):
        u = _rms_norm(h.float(), gamma_in, rms_norm_eps)
        q = (u @ W_q.float().T).reshape(batch, length, num_q_heads, head_dim)
        k = (u @ W_k.float().T).reshape(batch, length, num_kv_heads, head_dim)
        q = _rms_norm(q, gamma_q, rms_norm_eps).transpose(1, 2)
        k = _rms_norm(k, gamma_k, rms_norm_eps).transpose(1, 2)
        cos, sin = rope_cos.float().unsqueeze(1), rope_sin.float().unsqueeze(1)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin).repeat_interleave(num_q_heads // num_kv_heads, dim=1)
        logits = (q @ k.transpose(-1, -2)) * (head_dim ** -0.5)
        future_keys = torch.ones((length, length), device=h.device, dtype=torch.bool).triu_(1)
        log_p = F.log_softmax(logits.masked_fill_(future_keys, -torch.inf), dim=-1)
        return log_p.exp(), log_p


def _per_query_metrics(p_teacher, log_p_teacher, p_student, log_p_student):
    """Return KL, JSD, TV, and top-1 agreement per noninitial query."""
    p_teacher, log_p_teacher, p_student, log_p_student = (
        tensor.float()[..., 1:, :] for tensor in (p_teacher, log_p_teacher, p_student, log_p_student)
    )
    if not p_teacher.size(-2):
        raise ValueError("Attention divergence requires at least two query positions")

    # Zero-probability keys contribute zero, including the masked future keys.
    kl_term = torch.where(p_teacher > 0, log_p_teacher - log_p_student, 0.0)
    kl = (p_teacher * kl_term).sum(-1).clamp_min_(0.0)
    log_m = (0.5 * (p_teacher + p_student)).clamp_min_(1e-30).log_()
    teacher_term = torch.where(p_teacher > 0, log_p_teacher - log_m, 0.0)
    student_term = torch.where(p_student > 0, log_p_student - log_m, 0.0)
    jsd = 0.5 * ((p_teacher * teacher_term).sum(-1) + (p_student * student_term).sum(-1))
    tv = 0.5 * (p_teacher - p_student).abs().sum(-1)
    top1 = (p_teacher.argmax(-1) == p_student.argmax(-1)).float()
    return torch.stack((kl, jsd.clamp_min_(0.0), tv, top1), dim=-1)


def _summarize(metrics):
    by_sequence = metrics.mean(dim=(1, 2)).T.tolist()
    by_head = metrics.mean(dim=(0, 2)).T.tolist()
    by_head_kl = by_head[0]
    return {
        **dict(zip(MEAN_NAMES, metrics.mean(dim=(0, 1, 2)).tolist())),
        **{f"per_seq_{name}": means for name, means in zip(METRIC_NAMES, by_sequence)},
        **{f"by_head_{name}": means for name, means in zip(METRIC_NAMES, by_head)},
        "head_kl_median": median(by_head_kl),
        "head_kl_max": max(by_head_kl),
    }


def attention_prob_divergence(p_teacher, log_p_teacher, p_student, log_p_student):
    """Summarize teacher-to-candidate divergence over the full causal key support."""
    return _summarize(_per_query_metrics(p_teacher, log_p_teacher, p_student, log_p_student))


@torch.no_grad()
def capture_teacher_residuals(model, windows, layers, *, device, batch_size):
    """Collect FP32 pre-input-layernorm states on CPU in evaluation window order."""
    parts = {layer: [] for layer in layers}

    def capture(layer):
        def hook(_module, args):
            parts[layer].append(args[0].detach().to(device="cpu", dtype=torch.float32, copy=True))

        return hook

    residuals = {}
    with ExitStack() as stack:
        for layer in layers:
            norm = model.get_submodule(f"model.layers.{layer}.input_layernorm")
            stack.callback(norm.register_forward_pre_hook(capture(layer)).remove)
        for domain, rows in windows.items():
            for ids in rows.split(batch_size):
                model.model(input_ids=ids.to(device), use_cache=False)
            residuals[domain] = {layer: torch.cat(values) for layer, values in parts.items()}
            for values in parts.values():
                values.clear()
    return residuals


def _attention_weights(model, layer, *, exact_weight=None, hard=False):
    root = f"model.layers.{layer}"
    weights = {}
    for key, projection in (("W_q", "q_proj"), ("W_k", "k_proj")):
        path = f"{root}.self_attn.{projection}"
        if hard:
            # Checkpoint restoration uses hard_eval for mode detection. Set the
            # projection flags here to materialize hard signs and FP16 scales.
            model.get_submodule(path).hard_eval = True
        weights[key] = gauge._model_weight(model, path, exact_weight=exact_weight)
    for key, norm in (("gamma_in", "input_layernorm"),
                      ("gamma_q", "self_attn.q_norm"), ("gamma_k", "self_attn.k_norm")):
        weights[key] = gauge.effective_norm_weight(model.get_submodule(f"{root}.{norm}")).cpu()
    return weights


def _rtn_weights(weights, *, lab, fwht=None):
    result = weights.copy()
    for key in ("W_q", "W_k"):
        weight = weights[key]
        if fwht is not None:
            # QuaRot-R1 folds the canonical input gain into each projection.
            weight = fwht(weight * weights["gamma_in"])
        result[key] = gauge.q10_rtn(weight, lab=lab)
    if fwht is not None:
        result["gamma_in"] = torch.ones_like(weights["gamma_in"])
    return result


def _read_bonsai_norms(gguf, path, layers):
    # The BF16 loader rounds the GGUF's F32 norms, so read these gains directly.
    _, tensors, data_start = gguf.read_gguf_metadata_and_tensors(path)
    names = {"gamma_in": "attn_norm", "gamma_q": "attn_q_norm", "gamma_k": "attn_k_norm"}
    with path.open("rb") as stream:
        return {
            layer: {
                key: gguf.dequantize_gguf_tensor(stream, data_start, tensors[f"blk.{layer}.{name}.weight"])
                for key, name in names.items()
            }
            for layer in layers
        }


def _model_attention_settings(model, device):
    config = model.config
    position_ids = torch.arange(SEQ_LEN, device=device).unsqueeze(0)
    h = torch.empty((1, SEQ_LEN, config.hidden_size), device=device, dtype=torch.float32)
    cos, sin = model.model.rotary_emb.to(device)(h, position_ids)
    return {
        "num_q_heads": config.num_attention_heads,
        "num_kv_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "rms_norm_eps": config.rms_norm_eps,
        "rope_cos": cos,
        "rope_sin": sin,
    }


def _compare_layer(residuals, layer, teacher, candidate, *, device, batch_size, fwht):
    teacher = {key: value.to(device) if torch.is_tensor(value) else value for key, value in teacher.items()}
    candidate = {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in candidate.items()
    }
    domain_metrics = {}
    for domain, by_layer in residuals.items():
        parts = []
        for h in by_layer[layer].split(batch_size):
            h = h.to(device)
            teacher_probs = composed_attention_probs(h, **teacher)
            candidate_probs = composed_attention_probs(h if fwht is None else fwht(h), **candidate)
            parts.append(_per_query_metrics(*teacher_probs, *candidate_probs).cpu())
            del teacher_probs, candidate_probs
        domain_metrics[domain] = torch.cat(parts)

    by_domain = {domain: _summarize(metrics) for domain, metrics in domain_metrics.items()}
    macro_mean = {key: fmean(summary[key] for summary in by_domain.values()) for key in MEAN_NAMES}
    return {
        **_summarize(torch.cat(list(domain_metrics.values()))),
        "by_domain": by_domain,
        "macro_mean": macro_mean,
        "attn_kl_by_domain": {
            **{domain: summary["mean_kl"] for domain, summary in by_domain.items()},
            "macro_mean": macro_mean["mean_kl"],
        },
    }


@torch.no_grad()
def measure(args):
    torch.set_num_threads(args.threads)
    lab, gguf, quarot = gauge.load_lab_stack()
    baseline = gauge._load_baseline(lab, gguf, quarot)
    device = torch.device(args.device)
    windows = baseline.read_eval_windows(
        args.eval_splits, seq_len=SEQ_LEN, per_domain=args.seqs_per_domain,
        vocab_size=torch.iinfo(torch.int64).max, domains=args.domains,
    )
    masked_counts = {}
    for domain, ids in windows.items():
        mask = ids >= gauge.VOCAB_SIZE
        masked_counts[domain] = int(mask.sum())
        ids.masked_fill_(mask, 0)

    teacher = baseline.Qwen3ForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True,
    ).eval().to(device)
    if max(args.layers) >= len(teacher.model.layers):
        raise ValueError(f"Layer indices must be below {len(teacher.model.layers)}")
    residuals = capture_teacher_residuals(
        teacher, windows, args.layers, device=device, batch_size=args.eval_batch_size,
    )
    teacher_weights = {layer: _attention_weights(teacher, layer) for layer in args.layers}
    teacher_settings = _model_attention_settings(teacher, device)
    del teacher

    report = {
        "settings": {
            "domains": list(args.domains), "seqs_per_domain": args.seqs_per_domain,
            "seq_len": SEQ_LEN, "layers": list(args.layers), "eval_batch_size": args.eval_batch_size,
            "vocab_size": gauge.VOCAB_SIZE, "masked_context_ids": masked_counts,
            "rms_norm_eps": teacher_settings["rms_norm_eps"],
        },
        "models": {},
        "layers": {str(layer): {"candidates": {}} for layer in args.layers},
    }
    candidates = []
    if not args.skip_rtn:
        candidates.extend((("rtn_unrot", "rtn", False), ("rtn_rot", "rtn", True)))
    if args.bonsai_gguf is not None:
        candidates.append(("bonsai", "bonsai", args.bonsai_gguf))
    candidates.extend((label, "student", path) for label, path in args.student)

    for label, kind, source in candidates:
        if kind == "rtn":
            rotated = source
            settings = teacher_settings
            weights = {
                layer: _rtn_weights(reference, lab=lab, fwht=quarot.fwht if rotated else None)
                for layer, reference in teacher_weights.items()
            }
        else:
            if kind == "bonsai":
                model, info, exact_weight = gauge.load_bonsai(gguf, source, args.teacher)
                exact_norms = _read_bonsai_norms(gguf, source, args.layers)
            else:
                model, info, exact_weight = gauge.load_student(baseline, source, args.teacher)
                exact_norms = {}
            rotated = bool(info.get("quarot", False))
            model.eval()
            settings = _model_attention_settings(model, device)
            weights = {
                layer: {
                    **_attention_weights(model, layer, exact_weight=exact_weight, hard=kind == "student"),
                    **exact_norms.get(layer, {}),
                }
                for layer in args.layers
            }
            del model

        report["models"][label] = {"kind": kind, "quarot": rotated}
        for layer in args.layers:
            report["layers"][str(layer)]["candidates"][label] = _compare_layer(
                residuals, layer, {**teacher_settings, **teacher_weights[layer]},
                {**settings, **weights[layer]}, device=device, batch_size=args.eval_batch_size,
                fwht=quarot.fwht if rotated else None,
            )
    return report


def _domain_list(value):
    domains = tuple(part.strip() for part in value.split(","))
    if not all(domains) or len(set(domains)) != len(domains) or "macro_mean" in domains:
        raise argparse.ArgumentTypeError("Expected distinct domain names other than macro_mean")
    return domains


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--student", action="append", default=[], type=gauge._student_spec)
    parser.add_argument("--domains", type=_domain_list, default=("c4_val", "gsm8k_val"))
    parser.add_argument("--seqs-per-domain", type=gauge._positive_int, default=8)
    parser.add_argument("--layers", type=gauge._layer_list, default=(0, 14, 27))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=gauge._positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=gauge._positive_int, default=4)
    parser.add_argument("--skip-rtn", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    args.layers = tuple(dict.fromkeys(args.layers))
    labels = [label for label, _ in args.student]
    if len(labels) != len(set(labels)):
        parser.error("--student labels must be unique")
    if not args.self_test:
        if args.teacher is None or args.eval_splits is None or args.output is None:
            parser.error("--teacher, --eval-splits and --output are required")
        if args.skip_rtn and args.bonsai_gguf is None and not args.student:
            parser.error("at least one candidate is required")
    return args


@torch.no_grad()
def self_test():
    """Check normalization and pre-norm absorption on a synthetic GQA layer."""
    rng = torch.Generator().manual_seed(7)
    h = torch.randn(2, 24, 16, generator=rng)
    cos, sin = qwen3_rope(torch.arange(24)[None, :], head_dim=8, rope_theta=1_000_000.0)
    params = dict(
        gamma_in=torch.rand(16, generator=rng) + 0.5,
        W_q=torch.randn(32, 16, generator=rng), W_k=torch.randn(16, 16, generator=rng),
        gamma_q=torch.ones(8), gamma_k=torch.ones(8), num_q_heads=4, num_kv_heads=2,
        head_dim=8, rms_norm_eps=1e-6, rope_cos=cos, rope_sin=sin,
    )
    teacher = composed_attention_probs(h, **params)
    torch.testing.assert_close(teacher[0].sum(-1), torch.ones(2, 4, 24))
    scale = torch.logspace(-0.7, 0.7, 16)
    absorbed = dict(params, gamma_in=params["gamma_in"] * scale,
                    W_q=params["W_q"] / scale, W_k=params["W_k"] / scale)
    candidate = composed_attention_probs(h, **absorbed)
    summary = attention_prob_divergence(*teacher, *candidate)
    if summary["mean_kl"] >= 1e-6 or summary["mean_tv"] >= 1e-6:
        raise AssertionError(f"Pre-norm absorption changed the attention distribution: {summary}")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    print("diag_composed_attn_kl self-test passed")


def _print_table(report):
    print(f"{'layer':>5}  {'domain':<14} {'candidate':<16} {'mean KL':>11} "
          f"{'mean JSD':>11} {'mean TV':>11} {'top1_agree':>11}")
    for layer, entry in report["layers"].items():
        for label, result in entry["candidates"].items():
            for domain, stats in (*result["by_domain"].items(), ("macro_mean", result["macro_mean"])):
                print(f"{layer:>5}  {domain:<14} {label:<16} "
                      + " ".join(f"{stats[key]:>11.6g}" for key in MEAN_NAMES))


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        torch.set_num_threads(1)
        self_test()
        return
    report = measure(args)
    gauge.write_json(args.output, report)
    _print_table(report)


if __name__ == "__main__":
    main()
