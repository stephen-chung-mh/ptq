#!/usr/bin/env python3
"""Measure closed-loop token KL, attention divergence, and NS5 subspace overlap."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import math
from pathlib import Path
import re
from statistics import fmean

import torch
from safetensors import safe_open
from torch.nn import functional as F

if __package__:
    from . import diag_composed_attn_kl as attn
    from . import diag_gauge_nsr as gauge
    from . import load_q10_safetensors
else:
    import diag_composed_attn_kl as attn
    import diag_gauge_nsr as gauge
    import load_q10_safetensors


SEQ_LEN = attn.SEQ_LEN
VOCAB_SIZE = gauge.VOCAB_SIZE
CHUNK_POSITIONS = 128
DEFAULT_DOMAINS = ("c4_val", "gsm8k_val")
DEEP_LAYERS = (14, 21, 27)
GHOST_PROJS = ("self_attn.q_proj", "self_attn.k_proj", "mlp.down_proj")
OVERLAP_RANKS = (16, 64, 256)
BODY_SCALE_MAX = 8000.0

TOKEN_ROLES = ("result_digit", "other_digit", "math_operator", "reasoning_syntax", "other_prose")
ENTROPY_STRATA = ("H_lt_0.25", "H_0.25_1.0", "H_1.0_2.5", "H_ge_2.5")
RESULT_MARKERS = ("=", "<<", "####", "$")
OPERATOR_SYMBOLS = frozenset("+-*/=$%<>#")
MATH_PUNCTUATION = OPERATOR_SYMBOLS | frozenset("()[],.:")
REASONING_MARKERS = frozenset(
    "so therefore thus then first second third next finally total since because hence "
    "means answer step each left altogether combined remaining equals question solution".split()
)
ASCII_DIGIT = re.compile(r"[0-9]")


def classify_token_role(token: str, preceding_tokens=()) -> str:
    """Classify a decoded target using up to four preceding decoded tokens."""
    if ASCII_DIGIT.search(token):
        if re.match(r"\$[0-9]", token) or any(
            marker in preceding for preceding in preceding_tokens[-4:] for marker in RESULT_MARKERS
        ):
            return "result_digit"
        return "other_digit"
    stripped = token.strip()
    symbols = set(stripped)
    if symbols <= MATH_PUNCTUATION and symbols & OPERATOR_SYMBOLS:
        return "math_operator"
    if token.strip(" \t\r") in ("\n", "\n\n") or stripped.lower() in REASONING_MARKERS:
        return "reasoning_syntax"
    return "other_prose"


def sink_logit_rows(values):
    """Select the exact logit rows used by the lab's sink KL."""
    return values[:, 1:]


def target_roles(decoded):
    """Align next-token roles to sink KL, including the unlabeled final logit."""
    roles = [classify_token_role(decoded[t], decoded[max(0, t - 4):t])
             for t in range(2, len(decoded))]
    if len(decoded) >= 2:
        roles.append("other_prose")
    return roles


def decode_roles(tokenizer, rows):
    """Decode each distinct input token in isolation and keep window boundaries."""
    ids = rows.unique().tolist()
    text_by_id = dict(zip(
        ids,
        tokenizer.batch_decode(
            [[token] for token in ids], skip_special_tokens=False, clean_up_tokenization_spaces=False,
        ),
        strict=True,
    ))
    return torch.tensor([
        [TOKEN_ROLES.index(role) for role in target_roles([text_by_id[token] for token in row])]
        for row in rows.tolist()
    ])


def entropy_strata(entropy):
    return torch.bucketize(entropy, entropy.new_tensor((0.25, 1.0, 2.5)), right=True)


def partition_attribution(groups, strata, kl_by_candidate, student_labels):
    """Aggregate signed token-weighted contributions with a common denominator."""
    total = groups.numel()
    kl_by_candidate = {label: values.double() for label, values in kl_by_candidate.items()}
    mean_kl = {label: float(values.mean()) for label, values in kl_by_candidate.items()}
    excess = {label: mean_kl[label] - mean_kl["bonsai"] for label in student_labels
              if "bonsai" in mean_kl}
    result = {}
    for index, name in enumerate(strata):
        mask = groups == index
        count = int(mask.sum())
        frac = count / total
        stats = {}
        for label, values in kl_by_candidate.items():
            kl_sum = float(values[mask].sum())
            stats[label] = {"mean_kl": kl_sum / count if count else None,
                            "kl_contribution": kl_sum / total}
        for label, total_excess in excess.items():
            contribution = stats[label]["kl_contribution"] - stats["bonsai"]["kl_contribution"]
            stats[label].update(
                excess_kl=stats[label]["mean_kl"] - stats["bonsai"]["mean_kl"] if count else None,
                excess_contribution=contribution,
                share_of_total_excess=contribution / total_excess if total_excess else None,
            )
        result[name] = {"token_count": count, "token_frac": frac, "candidates": stats}
    return result


def projected_token_metrics(student, teacher, student_head, teacher_head, *,
                            compute_entropy, chunk_positions=CHUNK_POSITIONS):
    """Project native-precision hidden states and score FP32 KL over the full vocabulary."""
    shape = student.shape[:2]
    student = student.flatten(0, 1)
    teacher = teacher.flatten(0, 1)
    kl_parts, entropy_parts = [], []
    for s, t in zip(student.split(chunk_positions), teacher.split(chunk_positions), strict=True):
        log_q = F.linear(s, student_head).float().log_softmax(-1)
        logits_t = F.linear(t, teacher_head).float()
        p = logits_t.softmax(-1)
        kl_parts.append(F.kl_div(log_q, p, reduction="none").sum(-1))
        if compute_entropy:
            entropy_parts.append(-(p * logits_t.log_softmax(-1)).sum(-1))
    kl = sink_logit_rows(torch.cat(kl_parts).view(shape)).cpu()
    entropy = sink_logit_rows(torch.cat(entropy_parts).view(shape)).cpu() if compute_entropy else None
    return kl, entropy


@contextmanager
def capture_residuals(model, layers):
    """Expose pre-norm residuals from one candidate backbone pass at a time."""
    states = {}

    def capture(layer):
        def hook(_module, inputs):
            states[layer] = inputs[0].detach()
        return hook

    with ExitStack() as hooks:
        for layer in layers:
            norm = model.model.layers[layer].input_layernorm
            hooks.callback(norm.register_forward_pre_hook(capture(layer)).remove)
        yield states


def _entropy(probs, log_probs):
    return -(probs * log_probs.masked_fill(probs == 0, 0)).sum(-1)


def closed_loop_metrics(teacher_states, candidate_states, teacher_weights, candidate_weights):
    """Compare causal token distributions in each model's native residual basis."""
    teacher = attn.composed_attention_probs(teacher_states, **teacher_weights)
    candidate = attn.composed_attention_probs(candidate_states, **candidate_weights)
    metrics = attn._per_query_metrics(*teacher, *candidate)
    entropy_diff = _entropy(candidate[0][..., 1:, :], candidate[1][..., 1:, :])
    entropy_diff -= _entropy(teacher[0][..., 1:, :], teacher[1][..., 1:, :])
    return torch.cat((metrics, entropy_diff.unsqueeze(-1)), dim=-1)


ATTENTION_MEANS = (*attn.MEAN_NAMES, "entropy_diff")


def summarize_attention(metrics):
    kl = metrics[..., 0]
    return {
        **dict(zip(ATTENTION_MEANS, metrics.mean(dim=(0, 1, 2)).tolist(), strict=True)),
        "by_head_kl": kl.mean(dim=(0, 2)).tolist(),
        "per_seq_kl": kl.mean(dim=(1, 2)).tolist(),
    }


def attention_sanity(layers, labels):
    """Check strict RTN ordering for each requested deep layer and domain."""
    comparators = [label for label in labels if label != "rtn_rot"]
    checks = {}
    missing = [layer for layer in DEEP_LAYERS if str(layer) not in layers]
    if "rtn_rot" in labels and comparators:
        for layer in DEEP_LAYERS:
            if layer in missing:
                continue
            candidates = layers[str(layer)]["candidates"]
            rtn = candidates["rtn_rot"]
            checks[str(layer)] = {
                label: {
                    "macro_mean": rtn["macro_mean"]["mean_kl"] > candidates[label]["macro_mean"]["mean_kl"],
                    "by_domain": {
                        domain: row["mean_kl"] > candidates[label]["by_domain"][domain]["mean_kl"]
                        for domain, row in rtn["by_domain"].items()
                    },
                }
                for label in comparators
            }
    comparisons = [entry["macro_mean"] and all(entry["by_domain"].values())
                   for layer in checks.values() for entry in layer.values()]
    passed = None
    if comparisons:
        passed = all(comparisons)
        if passed and missing:
            passed = None
    return {"passed": passed, "rtn_present": "rtn_rot" in labels, "comparators": comparators,
            "missing_layers": missing, "strictly_higher": checks}


def load_teacher(baseline, path, device):
    model = baseline.Qwen3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    return model.to(device).eval().requires_grad_(False)


def is_safetensors_path(path):
    return Path(path).suffix == ".safetensors"


def read_windows(baseline, path, domains, per_domain, *, counts=None):
    rows = baseline.read_eval_windows(
        path, seq_len=SEQ_LEN, per_domain=per_domain,
        vocab_size=torch.iinfo(torch.int64).max, domains=domains,
    )
    # Use the same prefix vocabulary for every model, including Bonsai.
    masked_counts = {}
    for domain, ids in rows.items():
        if counts is not None:
            ids = rows[domain] = ids[:counts[domain]]
        mask = ids >= VOCAB_SIZE
        masked_counts[domain] = int(mask.sum())
        ids.masked_fill_(mask, 0)
    return rows, masked_counts


def attention_weights(model, layers, device, *, exact_weight=None, exact_norms=None, hard=False):
    settings = attn._model_attention_settings(model, device)
    embed = model.model.embed_tokens
    dtype = embed.compute_dtype if hasattr(embed, "compute_dtype") else embed.weight.dtype
    for key in ("rope_cos", "rope_sin"):
        settings[key] = settings[key].to(dtype=dtype)
    # Match the parameters consumed by the live backbone before FP32 composition.
    by_layer = {}
    for layer in layers:
        weights = attn._attention_weights(model, layer, exact_weight=exact_weight, hard=hard)
        if exact_norms is not None:
            weights.update(exact_norms[layer])
        by_layer[layer] = dict(settings, **{
            name: weight.to(device=device, dtype=dtype) for name, weight in weights.items()
        })
    return by_layer


def cache_teacher(model, windows, layers, device, batch_size, lab):
    """Reuse the reference pre-norm capture and save final hidden states on that pass."""
    batches = []

    def collect_final(_module, _inputs, output):
        batches.append(output.last_hidden_state.detach().cpu())

    with ExitStack() as hooks:
        hooks.callback(model.model.register_forward_hook(collect_final).remove)
        residuals = attn.capture_teacher_residuals(model, windows, layers, device=device, batch_size=batch_size)
    final_hidden = {}
    offset = 0
    for domain, rows in windows.items():
        count = math.ceil(len(rows) / batch_size)
        final_hidden[domain] = batches[offset:offset + count]
        offset += count
    head = lab.head_weight(model, batches[0].dtype)[:VOCAB_SIZE].detach()
    return residuals, final_hidden, head


@torch.no_grad()
def quantize_rotated_rtn(model, lab):
    """Build the Tier-0 QuaRot-R1 control with tied, rounded Q1_0 weights."""
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("RTN requires tied embeddings and LM head")
    lab.apply_quarot_r1(model, inplace=True, include_v_o_head_hadamard=True)
    # The embedding and the head share a parameter, so quantize it once.
    for path in (*lab.body_paths(model), "model.embed_tokens"):
        weight = model.get_submodule(path).weight
        for rows in lab._row_slices(weight.shape):
            weight[rows].copy_(gauge.q10_rtn(weight[rows], lab=lab))
    return model


def load_candidate(label, path, args, lab, gguf, baseline, device):
    if label == "rtn_rot":
        model = quantize_rotated_rtn(load_teacher(baseline, args.teacher, device), lab)
        return model, {"kind": "rtn_rot", "rotated": True}, None, None
    if label == "bonsai":
        model, _, weight = gauge.load_bonsai(gguf, path, args.teacher)
        norms = attn._read_bonsai_norms(gguf, path, args.layers)
        return model, {"kind": "bonsai", "rotated": False}, weight, norms
    if is_safetensors_path(path):
        path = Path(path)
        model = load_q10_safetensors.load_q10_qwen3(
            path, args.teacher, dtype=torch.bfloat16, device=device, local_files_only=True,
        )
        metadata = load_q10_safetensors.inspect_q10_safetensors(path)["metadata"]
        return model, {"kind": "safetensors_q10", "rotated": metadata.get("quarot_r1") == "true"}, None, None
    model, info, _ = gauge.load_student(baseline, path, args.teacher)
    return model, {"kind": "student", "rotated": bool(info["quarot"])}, None, None


def evaluate_candidate(model, args, lab, windows, teacher, teacher_weights, candidate_weights, entropy):
    residuals, final_hidden, teacher_head = teacher
    token_kl, by_domain = {}, {}
    with lab._evaluation_weights(model, hard=True), capture_residuals(model, args.layers) as states:
        for domain, rows in windows.items():
            parts = {layer: [] for layer in args.layers}
            kl_parts, entropy_parts = [], []
            compute_entropy = domain not in entropy
            for index, ids in enumerate(rows.split(args.eval_batch_size)):
                hidden = lab.final_hidden(model, ids.to(teacher_head.device))
                head = lab.head_weight(model, hidden.dtype)[:VOCAB_SIZE]
                kl, h = projected_token_metrics(
                    hidden, final_hidden[domain][index].to(hidden.device), head, teacher_head,
                    compute_entropy=compute_entropy,
                )
                kl_parts.append(kl)
                if compute_entropy:
                    entropy_parts.append(h)
                start = index * args.eval_batch_size
                for layer in args.layers:
                    teacher_states = residuals[domain][layer][start:start + len(ids)].to(hidden.device)
                    parts[layer].append(closed_loop_metrics(
                        teacher_states, states[layer], teacher_weights[layer], candidate_weights[layer],
                    ).cpu())
                states.clear()
            token_kl[domain] = torch.cat(kl_parts)
            if compute_entropy:
                entropy[domain] = torch.cat(entropy_parts)
            by_domain[domain] = {layer: summarize_attention(torch.cat(parts[layer])) for layer in args.layers}
    return token_kl, by_domain


def token_attribution(windows, roles, entropy, all_kl, student_labels):
    by_domain = {}
    for domain, rows in windows.items():
        kl = {label: values[domain] for label, values in all_kl.items()}
        means = {label: float(values.mean(dtype=torch.float64)) for label, values in kl.items()}
        by_domain[domain] = {
            "token_count": roles[domain].numel(),
            "unlabeled_final_logits": len(rows),
            "mean_kl": means,
            "total_excess_kl": {label: means[label] - means["bonsai"] for label in student_labels
                                if "bonsai" in means},
            "by_token_role": partition_attribution(roles[domain], TOKEN_ROLES, kl, student_labels),
            "by_teacher_entropy": partition_attribution(
                entropy_strata(entropy[domain]), ENTROPY_STRATA, kl, student_labels,
            ),
        }
    return {
        "sink_kl": {
            label: float(torch.cat(list(values.values())).mean(dtype=torch.float64))
            for label, values in all_kl.items()
        },
        "by_domain": by_domain,
    }


@torch.no_grad()
def run_token_and_attn(args, lab, gguf, baseline, device):
    from transformers import AutoTokenizer

    windows, masked_counts = read_windows(baseline, args.eval_splits, args.domains, args.seqs_per_domain)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    roles = {domain: decode_roles(tokenizer, rows) for domain, rows in windows.items()}
    teacher = load_teacher(baseline, args.teacher, device)
    validate_layers(teacher, args.layers)
    teacher_weights = attention_weights(teacher, args.layers, device)
    teacher_cache = cache_teacher(teacher, windows, args.layers, device, args.eval_batch_size, lab)
    del teacher

    specs = {}
    if not args.skip_rtn:
        specs["rtn_rot"] = None
    if args.bonsai_gguf is not None:
        specs["bonsai"] = args.bonsai_gguf
    specs.update(args.student)
    layers = {str(layer): {"candidates": {}} for layer in args.layers}
    all_kl, entropy, models = {}, {}, {}
    for label, path in specs.items():
        model, models[label], exact_weight, exact_norms = load_candidate(
            label, path, args, lab, gguf, baseline, device,
        )
        model = model.to(device).eval()
        weights = attention_weights(
            model, args.layers, device, exact_weight=exact_weight, exact_norms=exact_norms,
            hard=models[label]["kind"] == "student",
        )
        all_kl[label], attention = evaluate_candidate(
            model, args, lab, windows, teacher_cache, teacher_weights, weights, entropy,
        )
        for layer in args.layers:
            by_domain = {domain: values[layer] for domain, values in attention.items()}
            macro_mean = {key: fmean(row[key] for row in by_domain.values()) for key in ATTENTION_MEANS}
            layers[str(layer)]["candidates"][label] = {"by_domain": by_domain, "macro_mean": macro_mean}
        del model, weights
    return {
        "settings": {
            "domains": args.domains, "seqs_per_domain": args.seqs_per_domain, "seq_len": SEQ_LEN,
            "eval_batch_size": args.eval_batch_size, "vocab_size": VOCAB_SIZE, "masked_context_ids": masked_counts,
            "attention_precision": "fp32_composition_on_native_residuals",
        },
        "models": models,
        "a1": token_attribution(windows, roles, entropy, all_kl, [label for label, _ in args.student]),
        "a2": {"layers": layers, "sanity_check": attention_sanity(layers, specs)},
    }


def effective_weight_gradient_hook(accumulator):
    """Accumulate the unmasked FP32 dL/dW_eff from the live linear output."""
    def record(_module, inputs, output):
        activations = inputs[0].detach()

        # Earlier layers can be wholly frozen. Start the graph at the first target output.
        output.requires_grad_(True)

        def accumulate(grad_output):
            x = activations.reshape(-1, activations.shape[-1]).float()
            dy = grad_output.detach().reshape(-1, grad_output.shape[-1]).float()
            accumulator.addmm_(dy.T, x)

        output.register_hook(accumulate)
    return record


@torch.no_grad()
def cap_body_scales(model, lab):
    """Apply the training scale ceiling without changing stored signs."""
    for module in lab.quantized_modules(model):
        if isinstance(module, lab.Q10TiedVocab):
            continue
        ceiling = (BODY_SCALE_MAX / module.s0).log()
        module.phi.copy_(torch.minimum(module.phi, ceiling.clamp(-4.0, 4.0)))
        if bool((module._base_scales() > BODY_SCALE_MAX * (1 + 1e-6)).any()):
            raise ValueError("The body scale ceiling is incompatible with the checkpoint's base scales")


def collect_effective_gradients(student, inputs, targets, teacher_hidden, teacher_head, lab):
    gradients = {}
    with ExitStack() as stack:
        vocab_context = (lab.shared_vocab(student)
                         if isinstance(student.model.embed_tokens, lab.Q10TiedVocab) else nullcontext())
        stack.enter_context(vocab_context)
        for name, module in targets.items():
            if isinstance(module, lab.Q10Linear):
                accumulator = module.s0.new_zeros(
                    (module.out_features, module.in_features), dtype=torch.float32,
                )
            else:
                accumulator = torch.zeros(
                    (module.out_features, module.in_features), dtype=torch.float32, device=module.weight.device,
                )
            gradients[name] = accumulator
            stack.callback(module.register_forward_hook(effective_weight_gradient_hook(accumulator)).remove)
        hidden = sink_logit_rows(lab.final_hidden(student, inputs)).flatten(0, 1)
        weight = lab.head_weight(student, hidden.dtype)[:teacher_head.shape[0]]
        loss = lab._ProjectedKL.apply(
            hidden, weight, sink_logit_rows(teacher_hidden).flatten(0, 1), teacher_head,
            len(inputs), CHUNK_POSITIONS,
        )
        loss.backward()
    return gradients, float(loss.detach()) / (inputs.shape[1] - 1)


def ns5(matrix, lab):
    """Orient the matrix as in Muon and apply the lab's five BF16 iterations."""
    tall = matrix.shape[0] > matrix.shape[1]
    wide = matrix.T if tall else matrix
    norm = torch.linalg.vector_norm(wide, dtype=torch.float32).clamp_min_(1e-30)
    direction = lab._muon_polar(wide, norm).float()
    return direction.T if tall else direction


def finite_ns5_2x2_witness(lab, epsilons=(0.0, 0.05, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999)):
    """Compare the exact polar factor with finite-iteration NS5 on a masked 2x2 witness."""
    witness = []
    for eps in epsilons:
        exact_polar_00 = -(1.0 - eps) / math.sqrt((1.0 - eps) ** 2 + 4.0)
        masked = torch.tensor([[eps, 1.0], [1.0, 1.0]], dtype=torch.float32)
        ns5_00 = float(ns5(masked, lab)[0, 0])
        witness.append({
            "eps": float(eps), "exact_polar_00": exact_polar_00, "ns5_00": ns5_00,
            "exact_polar_negative": exact_polar_00 < 0.0, "ns5_negative": ns5_00 < 0.0,
        })
    return witness


def singular_bases(matrix, max_rank):
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    return u[:, :max_rank].contiguous().clone(), vh[:max_rank].T.contiguous().clone()


def top_k_overlap(reference, candidate, ranks=OVERLAP_RANKS):
    """Return normalized squared principal-angle cosines for left and right bases."""
    overlaps = {}
    for rank in ranks:
        if rank > reference[0].shape[1] or rank > candidate[0].shape[1]:
            overlaps[str(rank)] = None
            continue
        overlaps[str(rank)] = {
            side: min(1.0, float((left[:, :rank].T @ right[:, :rank]).square().sum()) / rank)
            for side, left, right in zip(("left", "right"), reference, candidate, strict=True)
        }
    return overlaps


def dead_energy(matrix, dead):
    groups = matrix.unflatten(-1, (dead.shape[1], -1))
    energy = groups.square().sum(-1, dtype=torch.float64)
    total = float(energy.sum())
    return float(energy[dead].sum()) / total if total else None


def bucket_alignment_stats(gradient_grouped, direction, masks, group_size, scales=None):
    """Measure alignment with the effective gradient within each scale bucket."""
    dir_grouped = direction.reshape(-1, gradient_grouped.shape[1], group_size)
    stats = {}
    for name in ("dead", "q1", "q4"):
        mask = masks[name]
        g_b = gradient_grouped[mask].reshape(-1).double()
        d_b = dir_grouped[mask].reshape(-1).double()
        count = g_b.numel()
        if count == 0:
            stats[name] = {
                "count": 0, "grad_cos": None, "sign_agree": None, "unweighted_inner": None,
                "weighted_inner": None, "weighted_cos": None, "weighted_ste_cos": None,
                "scale_weighted_sign_agree": None,
            }
            continue
        unweighted_inner = float(torch.dot(g_b, d_b))
        denom = float(torch.linalg.vector_norm(g_b) * torch.linalg.vector_norm(d_b))
        grad_cos = min(1.0, max(-1.0, unweighted_inner / denom)) if denom else None
        nz = g_b != 0
        sign_agree = None
        if bool(nz.any()):
            sign_agree = float((torch.sign(g_b[nz]) == torch.sign(d_b[nz])).double().mean())
        weighted_inner = weighted_cos = weighted_ste_cos = scale_weighted_sign_agree = None
        if scales is not None:
            a_b = scales[mask].unsqueeze(-1).expand(-1, group_size).reshape(-1).double()
            sqrt_a = a_b.sqrt()
            weighted_inner = float(torch.sum(a_b * g_b * d_b))
            weighted_cos_denom = float(
                torch.linalg.vector_norm(sqrt_a * g_b) * torch.linalg.vector_norm(sqrt_a * d_b)
            )
            weighted_cos = (
                min(1.0, max(-1.0, weighted_inner / weighted_cos_denom))
                if weighted_cos_denom else None
            )
            latent_gradient = a_b * g_b
            weighted_ste_denom = float(
                torch.linalg.vector_norm(latent_gradient) * torch.linalg.vector_norm(d_b)
            )
            weighted_ste_cos = (
                min(1.0, max(-1.0, weighted_inner / weighted_ste_denom))
                if weighted_ste_denom else None
            )
            if bool(nz.any()):
                sign_weight = a_b[nz] * g_b[nz].abs()
                scale_weighted_sign_agree = float(
                    sign_weight[torch.sign(g_b[nz]) == torch.sign(d_b[nz])].sum()
                    / sign_weight.sum()
                )
        stats[name] = {
            "count": int(count), "grad_cos": grad_cos, "sign_agree": sign_agree,
            "unweighted_inner": unweighted_inner, "weighted_inner": weighted_inner,
            "weighted_cos": weighted_cos, "weighted_ste_cos": weighted_ste_cos,
            "scale_weighted_sign_agree": scale_weighted_sign_agree,
        }
    return stats


@torch.no_grad()
def ghost_metrics(gradient, scales, taus, lab, *, ranks=OVERLAP_RANKS):
    if not torch.isfinite(scales).all() or not bool((scales > 0).all()):
        raise ValueError("Ghost-block scales must be finite and strictly positive")
    median = scales.median()
    dead = scales < 0.02 * median
    q25, q75 = torch.quantile(scales.flatten().float(), scales.new_tensor((0.25, 0.75), dtype=torch.float32))
    masks = {"dead": dead, "q1": scales <= q25, "q4": scales >= q75}
    p05, p95 = torch.quantile(scales.flatten(), scales.new_tensor((0.05, 0.95)))
    reference = ns5(gradient, lab)
    reference_norm = torch.linalg.vector_norm(reference)
    reference_bases = singular_bases(reference, max(ranks)) if reference_norm else None

    taus = sorted(set(taus) | {0.02})
    multipliers = {
        "sat": {str(tau): scales / (scales + tau * median) for tau in taus},
        "power": {"p05": (scales / median).sqrt(), "p1": scales / median},
    }
    variants = {}
    p1_energy = sat02_energy = None
    grouped = gradient.unflatten(-1, (-1, lab.GROUP_SIZE))
    bucket_alignment = {
        "p0": bucket_alignment_stats(grouped, reference, masks, lab.GROUP_SIZE, scales),
    }
    for family, entries in multipliers.items():
        variants[family] = {}
        for label, weights in entries.items():
            direction = ns5((grouped * weights.unsqueeze(-1)).flatten(1), lab)
            norm = torch.linalg.vector_norm(direction)
            cosine, overlap = None, None
            if reference_bases is not None and norm:
                cosine = float(torch.dot(reference.reshape(-1), direction.reshape(-1)) / (reference_norm * norm))
                cosine = min(1.0, max(-1.0, cosine))
                overlap = top_k_overlap(reference_bases, singular_bases(direction, max(ranks)), ranks)
            variants[family][label] = {"frob_cos": cosine, "top_k_overlap": overlap}
            if family == "sat" and label == "0.02":
                sat02_energy = dead_energy(direction, dead)
                bucket_alignment["sat02"] = bucket_alignment_stats(
                    grouped, direction, masks, lab.GROUP_SIZE, scales,
                )
            elif family == "power" and label == "p1":
                p1_energy = dead_energy(direction, dead)
                bucket_alignment["p1"] = bucket_alignment_stats(
                    grouped, direction, masks, lab.GROUP_SIZE, scales,
                )
    return {
        "median_scale": float(median),
        "p95_p05_ratio": float(p95 / p05),
        "dead_block_frac_tau02": float(dead.double().mean()),
        "dead_grad_energy_frac": dead_energy(gradient, dead),
        "dead_ns5_energy_frac_p0": dead_energy(reference, dead),
        "dead_ns5_energy_frac_p1": p1_energy,
        "dead_ns5_energy_frac_sat02": sat02_energy,
        "bucket_alignment": bucket_alignment,
        "variants": variants,
    }


def ghost_decision(cosine):
    if cosine is None:
        return None
    if cosine < 0.90:
        return "B1_POLLUTION"
    if cosine >= 0.98:
        return "B2_SAFE"
    return "INTERMEDIATE"


def run_ns5_ghost(args, lab, baseline):
    device = torch.device("cpu")
    per_domain = math.ceil(args.ghost_seqs / len(DEFAULT_DOMAINS))
    counts = dict(zip(DEFAULT_DOMAINS, (per_domain, args.ghost_seqs - per_domain), strict=True))
    windows, masked_counts = read_windows(baseline, args.eval_splits, DEFAULT_DOMAINS, per_domain, counts=counts)
    ids = torch.cat(list(windows.values()))
    teacher = load_teacher(baseline, args.teacher, device)
    with torch.no_grad():
        hidden = lab.final_hidden(teacher, ids)
        head = lab.head_weight(teacher, hidden.dtype)[:VOCAB_SIZE]
    del teacher

    safetensors_student = is_safetensors_path(args.ghost_student)
    if safetensors_student:
        student = load_q10_safetensors.load_q10_qwen3(
            args.ghost_student, args.teacher, dtype=torch.bfloat16, device=device, local_files_only=True,
        )
    else:
        student, _ = baseline.restore_checkpoint_student(
            args.ghost_student, args.teacher, mode="hard_ste", max_vocab_size=VOCAB_SIZE, hard_eval=True,
        )
    student.requires_grad_(False).train()
    validate_layers(student, args.ghost_layers)
    if not safetensors_student:
        cap_body_scales(student, lab)
    targets = {
        (layer, proj): student.get_submodule(f"model.layers.{layer}.{proj}")
        for layer in args.ghost_layers for proj in args.ghost_projs
    }
    scales = {}
    if safetensors_student:
        with safe_open(str(args.ghost_student), framework="pt", device="cpu") as archive:
            for layer, proj in targets:
                scales[layer, proj] = archive.get_tensor(
                    f"model.layers.{layer}.{proj}.q10_scales",
                ).float().clamp_max(BODY_SCALE_MAX)
    else:
        for key, module in targets.items():
            if not isinstance(module, lab.Q10Linear) or (module.mode, module.phase) != ("hard_ste", "hard"):
                raise ValueError("Each ghost projection must be a hard-phase hard_ste body linear")
            scales[key] = module.scales().detach().float().clamp_max(BODY_SCALE_MAX)
    gradients, sink_kl = collect_effective_gradients(student, ids, targets, hidden, head, lab)
    del student, targets, hidden, head

    projections = {}
    for (layer, proj), gradient in gradients.items():
        projections.setdefault(str(layer), {})[proj] = ghost_metrics(gradient, scales[layer, proj], args.taus, lab)
    q27 = projections.get("27", {}).get("self_attn.q_proj")
    cosine = q27["variants"]["sat"]["0.02"]["frob_cos"] if q27 is not None else None
    return {
        "settings": {
            "seq_len": SEQ_LEN, "seqs_by_domain": {domain: len(rows) for domain, rows in windows.items()},
            "masked_context_ids": masked_counts, "vocab_size": VOCAB_SIZE, "body_scale_max": BODY_SCALE_MAX,
            "taus": sorted(set(args.taus) | {0.02}), "subspace_ranks": OVERLAP_RANKS,
            "student_format": "safetensors_q10" if safetensors_student else "pt_checkpoint",
        },
        "sink_kl": sink_kl,
        "projections": projections,
        "decision_flag": ghost_decision(cosine),
        "witness_2x2_ns5": finite_ns5_2x2_witness(lab),
    }


def validate_layers(model, layers):
    if max(layers) >= len(model.model.layers):
        raise ValueError(f"Layer indices must be below {len(model.model.layers)}")


def tau_list(value):
    try:
        taus = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated positive taus") from exc
    if not all(math.isfinite(tau) and tau > 0 for tau in taus):
        raise argparse.ArgumentTypeError("Taus must be positive and finite")
    return taus


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-token-and-attn", action="store_true")
    parser.add_argument("--run-ns5-ghost", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--student", action="append", type=gauge._student_spec, default=[])
    parser.add_argument("--domains", type=attn._domain_list, default=DEFAULT_DOMAINS)
    parser.add_argument("--seqs-per-domain", type=gauge._positive_int, default=16)
    parser.add_argument("--layers", type=gauge._layer_list, default=(0, 7, 14, 21, 27))
    parser.add_argument("--eval-batch-size", type=gauge._positive_int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=gauge._positive_int, default=16)
    parser.add_argument("--skip-rtn", action="store_true")
    parser.add_argument("--ghost-student", type=Path)
    parser.add_argument("--ghost-layers", type=gauge._layer_list, default=(14, 27))
    parser.add_argument("--ghost-projs", type=attn._domain_list, default=GHOST_PROJS)
    parser.add_argument("--ghost-seqs", type=gauge._positive_int, default=4)
    parser.add_argument("--taus", type=tau_list, default=(0.01, 0.02, 0.05))
    args = parser.parse_args(argv)
    args.layers = tuple(dict.fromkeys(args.layers))
    args.ghost_layers = tuple(dict.fromkeys(args.ghost_layers))
    labels = [label for label, _ in args.student]
    if len(labels) != len(set(labels)):
        parser.error("Student labels must be unique")
    run = args.run_token_and_attn or args.run_ns5_ghost
    if not run and not args.self_test:
        parser.error("Select --run-token-and-attn, --run-ns5-ghost, or --self-test")
    if run and any(path is None for path in (args.teacher, args.eval_splits, args.output)):
        parser.error("--teacher, --eval-splits, and --output are required for diagnostic runs")
    if args.run_token_and_attn and args.skip_rtn and not (args.bonsai_gguf or args.student):
        parser.error("--skip-rtn requires a Bonsai model or a student")
    if args.run_ns5_ghost and args.ghost_student is None:
        parser.error("--run-ns5-ghost requires --ghost-student")
    return args


def self_test():
    import importlib
    import unittest

    name = "test_diag_h32_closedloop"
    tests = importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)
    suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test()
    if args.run_token_and_attn or args.run_ns5_ghost:
        torch.set_num_threads(args.threads)
        lab, gguf, quarot = gauge.load_lab_stack()
        baseline = gauge._load_baseline(lab, gguf, quarot)
        report = {}
        if args.run_token_and_attn:
            report["token_and_attn"] = run_token_and_attn(args, lab, gguf, baseline, torch.device(args.device))
        if args.run_ns5_ghost:
            report["ns5_ghost"] = run_ns5_ghost(args, lab, baseline)
        gauge.write_json(args.output, report)


if __name__ == "__main__":
    main()
