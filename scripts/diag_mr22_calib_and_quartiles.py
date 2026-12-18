#!/usr/bin/env python3
"""Measure closed-loop attention, token calibration, and checkpoint sign mobility."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
import re
from statistics import fmean, median

import torch
from torch.nn import functional as F

if __package__:
    from . import diag_composed_attn_kl as attn
    from . import diag_h32_closedloop as closedloop
else:
    import diag_composed_attn_kl as attn
    import diag_h32_closedloop as closedloop


gauge = closedloop.gauge
ALPHAS = tuple(step / 1000 for step in range(650, 1501, 25)) + (1.60, 1.75, 2.00)
RAW_ALPHA_INDEX = ALPHAS.index(1.0)
SCALE_TILE_POSITIONS = 16
SCALE_TILE_ALPHAS = 4
TOKEN_ROLES = closedloop.TOKEN_ROLES
ENTROPY_STRATA = closedloop.ENTROPY_STRATA
BODY_PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
HEAD_COUNTS = {"self_attn.q_proj": 16, "self_attn.k_proj": 8}


def summarize_query_attention(metrics, roles):
    """Reduce reference metrics of shape [batch, heads, non-sink queries, metrics]."""
    result_digit, operator, prose = map(TOKEN_ROLES.index, ("result_digit", "math_operator", "other_prose"))
    masks = {
        "all_queries": torch.ones_like(roles, dtype=torch.bool),
        "arith_queries": (roles == result_digit) | (roles == operator),
        "prose_queries": roles == prose,
    }
    queries = metrics.transpose(1, 2)
    if queries.shape[:2] != roles.shape:
        raise ValueError("Token roles must align with the non-sink attention queries")
    by_subset = {}
    for name, mask in masks.items():
        selected = queries[mask]
        if len(selected):
            means = selected.mean(dim=0, dtype=torch.float64)
            kl = means[:, 0].tolist()
            top1 = means[:, attn.METRIC_NAMES.index("top1_agree")].tolist()
        else:
            kl = top1 = [None] * queries.size(2)
        by_subset[name] = {
            "query_count": len(selected),
            "mean_kl": fmean(kl) if len(selected) else None,
            "top1_agree": fmean(top1) if len(selected) else None,
            "by_head_kl": kl,
            "by_head_top1_agree": top1,
            "median_head_kl": median(kl) if len(selected) else None,
            "worst3_heads_mean_kl": fmean(sorted(kl)[-3:]) if len(selected) else None,
            "max_head_kl": max(kl) if len(selected) else None,
        }
    return by_subset


def attention_vs_bonsai(student, bonsai):
    for subset in ("all_queries", "arith_queries"):
        row, reference = student[subset], bonsai[subset]
        row["heads_beating_bonsai"] = None
        row["worst3_delta_vs_bonsai"] = None
        if row["query_count"]:
            row["heads_beating_bonsai"] = sum(
                measured < baseline
                for measured, baseline in zip(row["by_head_kl"], reference["by_head_kl"], strict=True)
            )
            row["worst3_delta_vs_bonsai"] = row["worst3_heads_mean_kl"] - reference["worst3_heads_mean_kl"]


def teacher_token_metrics(logits):
    log_p = logits.float().log_softmax(dim=-1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=-1)
    return p, entropy, p.argmax(dim=-1)


def temperature_token_metrics(logits, teacher_probs, teacher_entropy, teacher_top1):
    """Return full-vocabulary KL at each alpha followed by raw top-1/top-5 agreement."""
    logits = logits.float()
    max_logit, top1 = logits.max(dim=-1)
    top5 = logits.topk(min(5, logits.size(-1)), dim=-1, sorted=False).indices
    centered = logits - max_logit.unsqueeze(-1)
    expected = (teacher_probs * centered).sum(dim=-1)

    # Centering once makes each exp/sum/log an exact logsumexp for positive alpha.
    # Reuse a smaller scratch tile to keep the 38 reductions cache-friendly.
    log_z = logits.new_empty((len(logits), len(ALPHAS)))
    alphas = logits.new_tensor(ALPHAS)
    scratch = logits.new_empty((SCALE_TILE_ALPHAS, min(len(logits), SCALE_TILE_POSITIONS), logits.size(-1)))
    for start in range(0, len(logits), SCALE_TILE_POSITIONS):
        positions = slice(start, start + SCALE_TILE_POSITIONS)
        tile = centered[positions]
        for index in range(0, len(alphas), SCALE_TILE_ALPHAS):
            scale_range = slice(index, index + SCALE_TILE_ALPHAS)
            scales = alphas[scale_range]
            work = scratch[:len(scales), :len(tile)]
            torch.mul(tile.unsqueeze(0), scales[:, None, None], out=work)
            log_z[positions, scale_range] = work.exp_().sum(dim=-1).log_().T

    kl = (log_z - expected[:, None] * alphas - teacher_entropy[:, None]).clamp_min_(0)
    top1_agree = top1 == teacher_top1
    top5_agree = (top5 == teacher_top1[:, None]).any(dim=-1)
    return torch.cat((kl, torch.stack((top1_agree, top5_agree), dim=1)), dim=1)


def summarize_temperature(metrics, entropy, roles):
    means = metrics.mean(dim=0, dtype=torch.float64)
    curve = means[:len(ALPHAS)]
    best = int(curve.argmin())
    raw, fitted = float(curve[RAW_ALPHA_INDEX]), float(curve[best])

    def stratify(groups, names):
        strata = {}
        for index, name in enumerate(names):
            values = metrics[groups == index]
            count = len(values)
            row = {"token_count": count, "token_frac": count / len(metrics)}
            stratum_means = values.mean(dim=0, dtype=torch.float64) if count else None
            own_best = int(stratum_means[:len(ALPHAS)].argmin()) if count else None
            row.update(
                raw_mean_kl=float(stratum_means[RAW_ALPHA_INDEX]) if count else None,
                at_domain_tfit_mean_kl=float(stratum_means[best]) if count else None,
                own_stratum_best_alpha=ALPHAS[own_best] if count else None,
                own_stratum_tfit_mean_kl=float(stratum_means[own_best]) if count else None,
                top1_agree=float(stratum_means[-2]) if count else None,
                top5_agree=float(stratum_means[-1]) if count else None,
                mean_kl_by_alpha=stratum_means[:len(ALPHAS)].tolist() if count else [None] * len(ALPHAS),
            )
            strata[name] = row
        return strata

    return {
        "token_count": len(metrics),
        "mean_teacher_entropy": float(entropy.mean(dtype=torch.float64)),
        "raw_mean_kl": raw,
        "best_alpha_overall": ALPHAS[best],
        "tfit_overall": 1 / ALPHAS[best],
        "tfit_mean_kl": fitted,
        "tfit_kl_reduction": raw - fitted,
        "overall_top1_agree": float(means[-2]),
        "overall_top5_agree": float(means[-1]),
        "mean_kl_by_alpha": curve.tolist(),
        "by_teacher_entropy": stratify(closedloop.entropy_strata(entropy), ENTROPY_STRATA),
        "by_token_role": stratify(roles, TOKEN_ROLES),
    }


def low_entropy_comparison(student, bonsai):
    student, bonsai = (row["by_teacher_entropy"][ENTROPY_STRATA[0]] for row in (student, bonsai))
    raw = student_fit = both_fit = student_fraction = both_fraction = top1_gap = verdict = None
    if student["token_count"]:
        raw = student["raw_mean_kl"] - bonsai["raw_mean_kl"]
        student_fit = student["at_domain_tfit_mean_kl"] - bonsai["raw_mean_kl"]
        both_fit = student["at_domain_tfit_mean_kl"] - bonsai["at_domain_tfit_mean_kl"]
        top1_gap = student["top1_agree"] - bonsai["top1_agree"]
        if raw > 0:
            student_fraction = (raw - student_fit) / raw
            both_fraction = (raw - both_fit) / raw
            if both_fraction >= 0.40:
                verdict = "CALIBRATION_DOMINANT"
            elif both_fraction < 0.15:
                verdict = "EXECUTION_OR_DATA_DOMINANT"
            else:
                verdict = "MIXED"
    return {
        "h_lt_025_excess_raw": raw,
        "h_lt_025_excess_at_student_tfit": student_fit,
        "h_lt_025_excess_both_tfit": both_fit,
        "frac_excess_removed_by_student_tfit": student_fraction,
        "frac_excess_removed_both_tfit": both_fraction,
        "h_lt_025_top1_student": student["top1_agree"],
        "h_lt_025_top1_bonsai": bonsai["top1_agree"],
        "h_lt_025_top1_gap": top1_gap,
        "verdict": verdict,
    }


def project_and_score(teacher_hidden, teacher_head, candidates, roles):
    """Project each model once per 128-position chunk and share the teacher distribution."""
    teacher_rows = closedloop.sink_logit_rows(torch.cat(teacher_hidden)).flatten(0, 1)
    candidate_rows = {
        label: closedloop.sink_logit_rows(torch.cat(hidden)).flatten(0, 1)
        for label, (hidden, _) in candidates.items()
    }
    parts = {label: [] for label in candidates}
    entropies = []
    for start in range(0, len(teacher_rows), closedloop.CHUNK_POSITIONS):
        positions = slice(start, start + closedloop.CHUNK_POSITIONS)
        teacher_probs, entropy, top1 = teacher_token_metrics(
            F.linear(teacher_rows[positions].to(teacher_head.device), teacher_head),
        )
        entropies.append(entropy.cpu())
        for label, (_, head) in candidates.items():
            logits = F.linear(candidate_rows[label][positions].to(head.device), head)
            parts[label].append(temperature_token_metrics(logits, teacher_probs, entropy, top1).cpu())
            del logits
    entropy = torch.cat(entropies)
    return {
        label: summarize_temperature(torch.cat(metrics), entropy, roles.flatten())
        for label, metrics in parts.items()
    }


def evaluate_candidate(model, args, lab, windows, roles, residuals, teacher_weights, candidate_weights, device):
    final_hidden, attention = {}, {}
    with lab._evaluation_weights(model, hard=True), closedloop.capture_residuals(model, args.layers) as states:
        head = None
        for domain, rows in windows.items():
            final_hidden[domain] = []
            parts = {layer: [] for layer in args.layers}
            start = 0
            for ids in rows.split(args.eval_batch_size):
                hidden = lab.final_hidden(model, ids.to(device))
                if head is None:
                    head = lab.head_weight(model, hidden.dtype)[:closedloop.VOCAB_SIZE].detach()
                final_hidden[domain].append(hidden.cpu())
                end = start + len(ids)
                for layer in args.layers:
                    teacher_states = residuals[domain][layer][start:end].to(device)
                    teacher = attn.composed_attention_probs(teacher_states, **teacher_weights[layer])
                    candidate = attn.composed_attention_probs(states[layer], **candidate_weights[layer])
                    parts[layer].append(attn._per_query_metrics(*teacher, *candidate).cpu())
                    del teacher, candidate
                states.clear()
                start = end
            attention[domain] = {
                layer: summarize_query_attention(torch.cat(parts[layer]), roles[domain])
                for layer in args.layers
            }
    return final_hidden, head, attention


@torch.no_grad()
def run_gsm8k_paradox(args):
    from transformers import AutoTokenizer

    lab, gguf, quarot = gauge.load_lab_stack()
    baseline = gauge._load_baseline(lab, gguf, quarot)
    device = torch.device(args.device)
    windows, masked_counts = closedloop.read_windows(baseline, args.eval_splits, args.domains, args.seqs_per_domain)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    roles = {domain: closedloop.decode_roles(tokenizer, rows) for domain, rows in windows.items()}
    teacher = closedloop.load_teacher(baseline, args.teacher, device)
    closedloop.validate_layers(teacher, args.layers)
    teacher_weights = closedloop.attention_weights(teacher, args.layers, device)
    residuals, teacher_hidden, teacher_head = closedloop.cache_teacher(
        teacher, windows, args.layers, device, args.eval_batch_size, lab,
    )
    del teacher

    specs = {"bonsai": args.bonsai_gguf} if args.bonsai_gguf is not None else {}
    specs.update(args.student)
    models, candidate_hidden = {}, {}
    layers = {str(layer): {"candidates": {}} for layer in args.layers}
    for label, path in specs.items():
        model, models[label], exact_weight, exact_norms = closedloop.load_candidate(
            label, path, args, lab, gguf, baseline, device,
        )
        model = model.to(device).eval()
        weights = closedloop.attention_weights(
            model, args.layers, device, exact_weight=exact_weight, exact_norms=exact_norms,
            hard=models[label]["kind"] == "student",
        )
        hidden, head, attention = evaluate_candidate(
            model, args, lab, windows, roles, residuals, teacher_weights, weights, device,
        )
        candidate_hidden[label] = hidden, head
        for layer in args.layers:
            by_domain = {domain: attention[domain][layer] for domain in windows}
            candidates = layers[str(layer)]["candidates"]
            if label != "bonsai" and "bonsai" in candidates:
                for domain, result in by_domain.items():
                    attention_vs_bonsai(result, candidates["bonsai"]["by_domain"][domain])
            candidates[label] = {"by_domain": by_domain}
        del model, weights
    del residuals, teacher_weights

    temperature = {
        domain: project_and_score(
            teacher_hidden[domain], teacher_head,
            {label: (hidden[domain], head) for label, (hidden, head) in candidate_hidden.items()},
            roles[domain],
        )
        for domain in windows
    }
    gsm8k = temperature.get("gsm8k_val", {})
    return {
        "settings": {
            "domains": args.domains,
            "seqs_by_domain": {domain: len(rows) for domain, rows in windows.items()},
            "seq_len": closedloop.SEQ_LEN,
            "eval_batch_size": args.eval_batch_size,
            "chunk_positions": closedloop.CHUNK_POSITIONS,
            "vocab_size": closedloop.VOCAB_SIZE,
            "masked_context_ids": masked_counts,
            "unlabeled_final_logit_role": "other_prose",
            "alphas": ALPHAS,
        },
        "models": models,
        "test1": {"layers": layers},
        "test2": {"by_domain": temperature},
        "test2_summary": {
            label: low_entropy_comparison(gsm8k[label], gsm8k["bonsai"])
            for label, _ in args.student if "bonsai" in gsm8k
        },
    }


def load_state_dict(path):
    checkpoint = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model_state_dict", "model"):
        state = checkpoint.get(key)
        if isinstance(state, Mapping):
            return state
    return checkpoint


def effective_scales(state, projection):
    s0, phi = (state[f"{projection}.{name}"].float() for name in ("s0", "phi"))
    scales = (s0 * phi.exp()).clamp_max_(closedloop.BODY_SCALE_MAX)
    if s0.shape != phi.shape or scales.ndim != 2 or not bool((scales > 0).all()):
        raise ValueError(f"Expected positive row-group scales for {projection}")
    return scales


def head_scale_metrics(log_scale, heads):
    """Use between-head variance of log scales and the ratio of head geometric means."""
    if log_scale.size(0) % heads:
        raise ValueError("Projection rows must divide evenly into heads")
    groups = log_scale.reshape(heads, -1)
    head_means = groups.mean(dim=1)
    total_variance = groups.var(correction=0)
    return {
        "r2_head": float(head_means.var(correction=0) / total_variance) if total_variance else None,
        "c_h_max_min_ratio": float((head_means.max() - head_means.min()).exp()),
    }


def projection_quartiles(parent, arm, projection, flips, heads=None):
    """Use equal-count parent quartiles with ties ordered by the stored group index."""
    a_parent = effective_scales(parent, projection)
    a_arm = effective_scales(arm, projection)
    if a_parent.shape != a_arm.shape or flips.ndim not in (2, 3) or a_parent.size(0) != flips.size(0):
        raise ValueError(f"Scale groups and latent rows must agree for {projection}")
    if flips.ndim == 2:
        groups_per_row = a_parent.size(1)
        if not groups_per_row or flips.size(1) % groups_per_row:
            raise ValueError(f"Latent columns must divide evenly into scale groups for {projection}")
        flips = flips.unflatten(1, (groups_per_row, flips.size(1) // groups_per_row))
    if flips.shape[:2] != a_parent.shape or not flips.numel():
        raise ValueError(f"Latent groups must match the scale groups for {projection}")
    quantiles = a_parent.new_tensor((0.05, 0.95))
    p05, p95 = torch.quantile(a_parent.flatten(), quantiles)
    a05, a95 = torch.quantile(a_arm.flatten(), quantiles)
    quartiles = a_parent.flatten().argsort(stable=True).tensor_split(4)
    log_parent, log_arm = a_parent.double().log(), a_arm.double().log()
    dlog = (log_arm - log_parent).flatten()
    group_size = flips.size(-1)
    group_flips = flips.sum(-1, dtype=torch.int32).flatten()
    fractions = [int(group_flips[q].sum()) / (len(q) * group_size) if len(q) else None for q in quartiles]
    result = {
        "parent_p95_p05": float(p95.double() / p05),
        "arm_p95_p05": float(a95.double() / a05),
        "total_flip_frac": int(group_flips.sum()) / flips.numel(),
        "q1_to_q4_flip_fracs": fractions,
        "q4_over_q1_flip_ratio": fractions[3] / fractions[0] if fractions[0] and fractions[3] is not None else None,
        "q1_to_q4_dlog_scale": [float(dlog[q].mean()) if len(q) else None for q in quartiles],
    }
    if heads is not None:
        result.update(head_scale_metrics(log_arm, heads))
        result.update({f"parent_{name}": value for name, value in head_scale_metrics(log_parent, heads).items()})
    return result


def audit_arm(parent, arm, quartile_layers):
    suffixes = tuple(f".{projection}.w_lat" for projection in BODY_PROJECTIONS)
    layers = sorted({int(name.split(".")[2]) for name in parent
                     if name.startswith("model.layers.") and name.endswith(suffixes)})
    if not layers or not set(quartile_layers).issubset(layers):
        raise ValueError("The parent checkpoint must contain the requested body layers")
    by_layer = {}
    total_flips, total_weights = Counter(), Counter()
    for layer in layers:
        layer_flips, layer_weights = 0, 0
        projections = {}
        for name in BODY_PROJECTIONS:
            projection = f"model.layers.{layer}.{name}"
            key = f"{projection}.w_lat"
            parent_latent, arm_latent = parent[key], arm[key]
            if parent_latent.shape != arm_latent.shape:
                raise ValueError(f"Parent and arm latent shapes differ for {projection}")
            flips = (parent_latent >= 0) ^ (arm_latent >= 0)
            count, weights = int(flips.sum(dtype=torch.int32)), flips.numel()
            layer_flips += count
            layer_weights += weights
            total_flips[name] += count
            total_weights[name] += weights
            if layer in quartile_layers:
                projections[name] = projection_quartiles(parent, arm, projection, flips, HEAD_COUNTS.get(name))
        by_layer[str(layer)] = {"body_flip_frac": layer_flips / layer_weights}
        if projections:
            by_layer[str(layer)]["projections"] = projections
    return {
        "layers": by_layer,
        "body_flip_frac": sum(total_flips.values()) / sum(total_weights.values()),
        "all_layers_by_projection": {
            name: {"total_flip_frac": total_flips[name] / total_weights[name]} for name in BODY_PROJECTIONS
        },
    }


@torch.no_grad()
def run_quartile_audit(args):
    parent = load_state_dict(args.parent)
    return {
        "settings": {"quartile_layers": args.quartile_layers, "body_scale_max": closedloop.BODY_SCALE_MAX},
        "arms": {label: audit_arm(parent, load_state_dict(path), args.quartile_layers) for label, path in args.arm},
    }


def report_alias(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Use a public alias with letters, numbers, underscores, or hyphens")
    return value


def labeled_path(value):
    label, separator, path = value.partition("=")
    if not separator or not path.strip():
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    return report_alias(label), Path(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-gsm8k-paradox", action="store_true")
    modes.add_argument("--run-quartile-audit", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--student", type=labeled_path, action="append", default=[], metavar="LABEL=PATH",
                        help="Use a public label in the JSON report")
    parser.add_argument("--domains", type=attn._domain_list, default=closedloop.DEFAULT_DOMAINS)
    parser.add_argument("--seqs-per-domain", type=gauge._positive_int, default=16)
    parser.add_argument("--layers", type=gauge._layer_list, default=(0, 7, 14, 21, 27))
    parser.add_argument("--eval-batch-size", type=gauge._positive_int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=gauge._positive_int, default=24)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--arm", type=labeled_path, action="append", default=[], metavar="LABEL=PATH",
                        help="Use a public label in the JSON report")
    parser.add_argument("--quartile-layers", type=gauge._layer_list, default=(0, 14, 27))
    args = parser.parse_args(argv)

    if args.run_gsm8k_paradox:
        if args.teacher is None or args.eval_splits is None or not (args.bonsai_gguf or args.student):
            parser.error("--run-gsm8k-paradox requires --teacher, --eval-splits, and at least one candidate")
        labels = [label for label, _ in args.student]
        if set(labels) & {"teacher", "bonsai", "rtn_unrot", "rtn_rot"}:
            parser.error("--student labels must use nonreserved model aliases")
        try:
            args.domains = tuple(map(report_alias, args.domains))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        args.layers = tuple(dict.fromkeys(args.layers))
    else:
        if args.parent is None or not args.arm:
            parser.error("--run-quartile-audit requires --parent and at least one --arm")
        labels = [label for label, _ in args.arm]
        args.quartile_layers = tuple(dict.fromkeys(args.quartile_layers))
    if len(labels) != len(set(labels)):
        parser.error("Candidate labels must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.run_gsm8k_paradox:
        report = {"gsm8k_paradox": run_gsm8k_paradox(args)}
    else:
        report = {"quartile_audit": run_quartile_audit(args)}
    gauge.write_json(args.output, report)


if __name__ == "__main__":
    main()
