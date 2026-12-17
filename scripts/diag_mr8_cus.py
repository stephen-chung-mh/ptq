#!/usr/bin/env python3
"""Run the post-Wave-8b diagnostics on the four held-out evaluation splits."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F

import diag_layer_ladder_entropy as ladder
from diag_grad_lag_flips import PROJECTION_PATHS, SPECTRAL_PROJECTIONS, VOCAB_SIZE, write_json


DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")
TEMP_DOMAINS = DOMAINS[:2]
ENTROPY_BOUNDS = (0.25, 1.0, 2.0, 4.0)
ENTROPY_BINS = ("[0,0.25)", "[0.25,1)", "[1,2)", "[2,4)", "[4,inf)")
DIGIT_BINS = ("result_digit", "other_digit", "non_digit")
NSR_RANKS = (16, 64, 256, 1024)
TEMP_CACHE_BYTES = 3 * (1 << 30)


def load_lab_stack():
    """Load the bundled lab modules."""
    from src import binary17b_lab, gguf_q10, quarot_q10

    return binary17b_lab, gguf_q10, quarot_q10


def q10_rtn(weight, *, fp16_scale=True, lab):
    quantized = torch.empty_like(weight, dtype=torch.float32)
    for rows in lab._row_slices(weight.shape):
        groups = weight[rows].float().unflatten(1, (-1, lab.GROUP_SIZE))
        scale = groups.abs().mean(-1, keepdim=True).clamp_min_(1e-6)
        if fp16_scale:
            scale = scale.half().float()
        quantized[rows] = (lab.sign_nz(groups) * scale).flatten(1)
    return quantized


def golden_temperature(nll):
    lo, hi = math.log(0.35), math.log(3.0)
    inv_phi = (math.sqrt(5) - 1) / 2
    left = hi - inv_phi * (hi - lo)
    right = lo + inv_phi * (hi - lo)
    a, b = nll(math.exp(left)), nll(math.exp(right))
    for _ in range(28):
        if a <= b:
            hi, right, b = right, left, a
            left = hi - inv_phi * (hi - lo)
            a = nll(math.exp(left))
        else:
            lo, left, a = left, right, b
            right = lo + inv_phi * (hi - lo)
            b = nll(math.exp(right))
    return math.exp((hi + lo) / 2)


def make_fold_nll(hidden, ids, weight, chunk_size, *, cache_logits=True):
    # Next-token CE scores the prediction at t - 1 against target t.
    targets = ids[:, 1:].flatten()
    valid = (targets >= 0) & (targets < len(weight))
    labels = targets[valid].to(weight.device)
    rows = hidden[:, :-1].flatten(0, 1)[valid].to(weight.device)
    count = len(labels)
    if not count:
        raise ValueError("Temperature fold contains no in-vocabulary targets")

    cache = None
    chunk_size = min(chunk_size, 2048)
    if cache_logits and count * len(weight) * 2 <= TEMP_CACHE_BYTES:
        cache = torch.empty((count, len(weight)), dtype=torch.bfloat16, device=weight.device)
        for dest, states in zip(cache.split(chunk_size), rows.split(chunk_size), strict=True):
            dest.copy_(ladder.project_logits(states, weight))

    def nll(temperature):
        total = torch.zeros((), dtype=torch.float64, device=weight.device)
        chunks = cache.split(chunk_size) if cache is not None else rows.split(chunk_size)
        for block, target in zip(chunks, labels.split(chunk_size), strict=True):
            logits = block.float() if cache is not None else ladder.project_logits(block, weight)
            logits.mul_(1.0 / temperature)
            total += F.cross_entropy(logits, target, reduction="none").sum(dtype=torch.float64)
        return float(total) / count

    return nll, count, len(targets) - count


def temperature_fit(hidden, ids, weight, chunk_size):
    midpoint = len(ids) // 2
    folds = (slice(None, midpoint), slice(midpoint, None))
    temperatures, baseline, held_out, counts, excluded = [], [], [], [], []
    # Keep only one vocabulary-sized fold cache on the device at a time.
    for fold in folds:
        nll, count, masked = make_fold_nll(hidden[fold], ids[fold], weight, chunk_size)
        temperatures.append(golden_temperature(nll))
        baseline.append(nll(1.0))
        counts.append(count)
        excluded.append(masked)
        del nll
    for fold, temperature in zip(folds, reversed(temperatures), strict=True):
        nll, _, _ = make_fold_nll(hidden[fold], ids[fold], weight, chunk_size, cache_logits=False)
        held_out.append(nll(temperature))
        del nll
    nll_t1 = math.fsum(value * count for value, count in zip(baseline, counts, strict=True)) / sum(counts)
    nll_tfit = math.fsum(held_out) / 2
    return dict(t_fit_0=temperatures[0], t_fit_1=temperatures[1], nll_tfit=nll_tfit,
                ppl_tfit=math.exp(nll_tfit), nll_t1=nll_t1, ppl_t1=math.exp(nll_t1),
                delta_nll=nll_t1 - nll_tfit, fold_token_counts=counts,
                fold_excluded_targets=excluded)


def layer_indices(model, layers):
    last = len(model.model.layers) - 1
    return sorted({min(layer, last) for layer in layers})


def cache_hidden(lab, model, windows, *, device, batch_size):
    cuts = {layer: ladder.cut_module(model, layer)
            for layer in layer_indices(model, (0, 1, 2, 14, 27))}
    norms = {layer: [] for layer in cuts}
    hidden = {}
    for domain, rows in windows.items():
        batches = []
        for ids in rows.split(batch_size):
            if domain == "c4_val":
                with ladder.capture_cuts(cuts) as captured:
                    batch_hidden = ladder.final_hidden(lab, model, ids.to(device), True)
                for layer, value in captured.items():
                    norms[layer].append(value.float().norm(dim=-1).cpu())
            else:
                batch_hidden = ladder.final_hidden(lab, model, ids.to(device), True)
            batches.append(batch_hidden.cpu())
        hidden[domain] = torch.cat(batches)

    spikes = {}
    for layer, chunks in norms.items():
        values = torch.cat(chunks)
        rest = values[:, 1:].flatten()
        tok0_mean = float(values[:, 0].mean())
        rest_mean, rest_max = float(rest.mean()), float(rest.max())
        rest_median, rest_p99 = torch.quantile(rest, torch.tensor([0.5, 0.99])).tolist()
        spikes[f"L{layer}"] = dict(
            tok0_mean=tok0_mean, rest_mean=rest_mean, rest_median=rest_median,
            rest_p99=rest_p99, rest_max=rest_max,
            tok0_spike=tok0_mean / rest_median if rest_median else None,
            mean_over_med=rest_mean / rest_median if rest_median else None,
            max_over_med=rest_max / rest_median if rest_median else None,
        )
    return hidden, spikes


def log_kl(log_p, log_q, p):
    return (p * (log_p - log_q)).sum(-1)


def domain_means(totals, windows):
    counts = {domain: ids.size(0) * (ids.size(1) - 1) for domain, ids in windows.items()}
    return dict(mean=math.fsum(totals.values()) / sum(counts.values()),
                by_domain={domain: totals[domain] / count for domain, count in counts.items()})


def readout_r1_tax(lab, fwht, hidden, teacher_weight, windows, chunk_size):
    weight = teacher_weight.float()
    rotated_weight = torch.empty_like(weight)
    for rows in lab._row_slices(weight.shape):
        rotated_weight[rows] = fwht(weight[rows])
    weights = {"fwht_sanity_kl": (rotated_weight, True)}
    for frame, source in (("unrot", weight), ("rot", rotated_weight)):
        for dtype, fp16_scale in (("fp16", True), ("fp32", False)):
            weights[f"kl_{frame}_{dtype}"] = (q10_rtn(source, fp16_scale=fp16_scale, lab=lab), frame == "rot")

    sums = torch.zeros((len(weights), len(windows)), dtype=torch.float64, device=weight.device)
    for index, (domain, states) in enumerate(hidden.items()):
        rows = states[:, 1:].flatten(0, 1)
        for batch in rows.split(chunk_size):
            original = batch.to(device=weight.device, dtype=torch.float32)
            rotated = fwht(original)
            log_p = ladder.project_logits(original, weight).log_softmax(-1)
            p = log_p.exp()
            for column, (candidate, use_rotation) in enumerate(weights.values()):
                log_q = ladder.project_logits(rotated if use_rotation else original, candidate).log_softmax(-1)
                sums[column, index] += log_kl(log_p, log_q, p).sum(dtype=torch.float64)

    result = {name: domain_means(dict(zip(windows, total, strict=True)), windows)
              for name, total in zip(weights, sums.tolist(), strict=True)}
    for dtype in ("fp16", "fp32"):
        rot, unrot = result[f"kl_rot_{dtype}"], result[f"kl_unrot_{dtype}"]
        result[f"r1_tax_{dtype}"] = dict(mean=rot["mean"] - unrot["mean"],
                                          by_domain={key: rot["by_domain"][key] - unrot["by_domain"][key]
                                                     for key in windows})
    sanity = result.pop("fwht_sanity_kl")
    assert abs(sanity["mean"]) < 1e-3 and all(abs(x) < 1e-3 for x in sanity["by_domain"].values()), sanity
    return dict(cut=27, fwht_sanity_kl=sanity["mean"], fwht_sanity_kl_by_domain=sanity["by_domain"],
                actual_heads={}, **result)


def digit_categories(tokenizer, rows):
    @lru_cache(maxsize=VOCAB_SIZE)
    def fragment(token):
        return tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    categories = []
    for sequence in rows.tolist():
        rhs = False
        sequence_categories = []
        for index, token in enumerate(sequence):
            text = fragment(token)
            if index:
                has_digit = re.search(r"[0-9]", text) is not None
                sequence_categories.append((0 if rhs else 1) if has_digit else 2)
            # Update only after classification. Characters after the last
            # newline or equals sign determine the state for the next token.
            for char in text:
                if char == "=":
                    rhs = True
                elif char in "\r\n" or char.isalpha():
                    rhs = False
        categories.append(sequence_categories)
    return torch.tensor(categories, dtype=torch.long)


def entropy_rows(totals):
    all_count, all_kl = totals.sum(dim=0).tolist()
    return {
        label: dict(count=int(count), frac=count / all_count if all_count else 0.0,
                    mean_kl=total / count if count else None, kl_share=total / all_kl if all_kl else None)
        for label, (count, total) in zip(ENTROPY_BINS, totals.tolist(), strict=True)
    }


def digit_rows(totals):
    return {
        label: dict(count=int(count), mean_kl=kl / count if count else None,
                    teacher_argmax_agree=agree / count if count else None,
                    student_top5_contains_teacher_argmax=top5 / count if count else None,
                    mean_teacher_entropy=entropy / count if count else None)
        for label, (count, kl, agree, top5, entropy) in zip(DIGIT_BINS, totals.tolist(), strict=True)
    }


def compare_candidate(fwht, hidden, teacher_hidden, head, exact_head, teacher_head, windows, digits,
                      *, rotated, chunk_size):
    device = head.device
    bounds = torch.tensor(ENTROPY_BOUNDS, device=device)
    entropy_totals = torch.zeros((len(windows), len(ENTROPY_BINS), 2), dtype=torch.float64, device=device)
    digit_totals = torch.zeros((len(DIGIT_BINS), 5), dtype=torch.float64, device=device)
    readout_totals = torch.zeros(len(windows), dtype=torch.float64, device=device)
    teacher_fp32 = teacher_head.float()

    for index, (domain, ids) in enumerate(windows.items()):
        length = ids.size(1)
        teacher_rows = teacher_hidden[domain].flatten(0, 1)
        model_rows = hidden[domain].flatten(0, 1)
        digit_labels = F.pad(digits, (0, 1), value=-1).flatten().to(device) if domain == "gsm8k_val" else None
        for rows, positions in ladder.position_chunks(length, ids.numel(), chunk_size, device):
            t = teacher_rows[rows].to(device)
            s = model_rows[rows].to(device)
            log_p = ladder.project_logits(t, teacher_head).log_softmax(-1)
            p = log_p.exp()
            model_logits = ladder.project_logits(s, head)
            kl = log_kl(log_p, model_logits.log_softmax(-1), p)
            entropy = -(p * log_p).sum(-1)
            bins = torch.bucketize(entropy, bounds, right=True)
            keep = positions != 0
            for bucket in range(len(ENTROPY_BINS)):
                mask = keep & (bins == bucket)
                entropy_totals[index, bucket, 0] += mask.sum()
                entropy_totals[index, bucket, 1] += (kl * mask).sum(dtype=torch.float64)

            if digit_labels is not None:
                # A target at t is scored against the next-token prediction
                # from t - 1. The padding drops the final logit every sequence.
                category = digit_labels[rows]
                t_argmax = log_p.argmax(-1)
                s_argmax = model_logits.argmax(-1)
                top5 = model_logits.topk(min(5, len(head)), dim=-1).indices
                agrees = t_argmax == s_argmax
                contains = (top5 == t_argmax[:, None]).any(-1)
                for bucket in range(len(DIGIT_BINS)):
                    mask = category == bucket
                    digit_totals[bucket] += torch.stack((
                        mask.sum(), (kl * mask).sum(dtype=torch.float64), (agrees & mask).sum(),
                        (contains & mask).sum(), (entropy * mask).sum(dtype=torch.float64),
                    ))
            del log_p, p, model_logits

            states = t.float()
            log_p = ladder.project_logits(states, teacher_fp32).log_softmax(-1)
            if rotated:
                states = fwht(states)
            log_q = ladder.project_logits(states, exact_head).log_softmax(-1)
            readout_totals[index] += (log_kl(log_p, log_q, log_p.exp()) * keep).sum(dtype=torch.float64)

    entropy_report = {domain: entropy_rows(total)
                      for domain, total in zip(windows, entropy_totals, strict=True)}
    entropy_report["overall"] = entropy_rows(entropy_totals.sum(dim=0))
    readout = domain_means(dict(zip(windows, readout_totals.tolist(), strict=True)), windows)
    return entropy_report, digit_rows(digit_totals), readout


def projection_paths(model, layers, projections):
    return [f"model.layers.{layer}.{projection}" for layer in layer_indices(model, layers)
            for projection in projections]


def activation_samples(lab, model, rows, paths, indices, *, device, batch_size):
    parts = {path: [] for path in paths}
    positions = None

    def capture(path):
        def hook(_module, args):
            x = args[0]
            selected = x.flatten(0, 1).index_select(0, positions)
            parts[path].append(selected.float())
        return hook

    # Convert flattened non-sink ordinals to physical input positions.
    length = rows.size(1)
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
    return {path: torch.cat(values) for path, values in parts.items()}


def subspace_metrics(weight, reference, x, vh):
    weight, reference = weight.float(), reference.float()
    ref_sq = reference.square().sum(dtype=torch.float64).clamp_min(1e-30)
    alpha = (weight * reference).sum(dtype=torch.float64) / ref_sq
    error = weight - alpha.to(torch.float32) * reference
    error_sq = error.square().sum(dtype=torch.float64).clamp_min(1e-30)
    width = reference.size(1)
    ranks = [r for r in NSR_RANKS if r < min(x.size(0), width)]
    projection = error @ vh[:max(ranks)].T if ranks else None
    ranked = {}
    for r in ranks:
        frac = projection[:, :r].square().sum(dtype=torch.float64) / error_sq
        ranked[str(r)] = dict(frac_in_top_r=float(frac), nsr_r=float(frac * (width / r)))
    act_err = (error @ x.T).square().sum(dtype=torch.float64)
    iso_act = error_sq * (x.square().sum(dtype=torch.float64) / width)
    return dict(alpha=float(alpha), rel_err=float((error_sq / ref_sq).sqrt()),
                nsr_act=float(act_err / iso_act.clamp_min(1e-30)), by_rank=ranked)


def nsr_reference(activations, model, *, weights=None):
    frame = {}
    for path, x in activations.items():
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        frame[path] = (model.get_submodule(path).weight.cpu() if weights is None else weights[path],
                       x.cpu(), vh[:max(NSR_RANKS)].contiguous().cpu())
    return frame


def nsr_candidate(frame, candidate_weight, device):
    result = {}
    for path, (reference, x, vh) in frame.items():
        reference, x, vh = (tensor.to(device=device, dtype=torch.float32)
                             for tensor in (reference, x, vh))
        layer, projection = path.split(".", 3)[2:]
        result.setdefault(f"L{layer}", {})[projection] = subspace_metrics(
            candidate_weight(path, reference), reference, x, vh,
        )
    return result


def split_pool_selection(pool, order):
    sizes = torch.tensor([len(indices) for indices in pool.values()])
    ends = sizes.cumsum(0)
    order = order.sort().values
    boundaries = [0, *torch.searchsorted(order, ends).tolist()]
    starts = (ends - sizes).tolist()
    return {path: indices[order[lo:hi] - start]
            for (path, indices), start, lo, hi in zip(pool.items(), starts, boundaries[:-1], boundaries[1:],
                                                      strict=True)
            if hi > lo}


def edit_energy(scales_sq, selection, *, entries_per_group, factor):
    return math.fsum(float(scales_sq[path][indices // entries_per_group].sum())
                     for path, indices in selection.items()) * factor


@contextmanager
def temporary_entries(tensors, selection, *, zero):
    saved = []
    try:
        for path, indices in selection.items():
            flat = tensors[path].view(-1)
            indices = indices.to(flat.device)
            original = flat[indices]
            saved.append((flat, indices, original))
            if zero:
                flat[indices] = 0
            elif original.is_floating_point():
                # The hard sign convention treats both signed zeros as positive.
                flipped = (-original).masked_fill_(original == 0, -torch.finfo(original.dtype).tiny)
                flat[indices] = flipped
            else:
                flat[indices] = -original
        yield
    finally:
        for flat, indices, original in reversed(saved):
            flat[indices] = original


def perturbations(lab, student, windows, teacher_hidden, teacher_head, references, args):
    windows = {domain: ids[:args.perturb_seqs_per_domain] for domain, ids in windows.items()}
    teacher_hidden = {domain: states[:len(windows[domain])] for domain, states in teacher_hidden.items()}
    paths = projection_paths(student, args.revert_layers, PROJECTION_PATHS)
    modules = {path: student.get_submodule(path) for path in paths}
    sources, scales_sq, scales, d0, d9 = {}, {}, {}, {}, {}
    rng = torch.Generator().manual_seed(args.seed)
    group_size = lab.GROUP_SIZE
    for path, module in modules.items():
        if not isinstance(module, lab.Q10Linear) or module.lowrank_ranks is not None:
            raise ValueError(f"Sign reversion requires a dense g128 latent or sign tensor at {path}")
        source = module.source()
        reference = references[path].to(source.device)
        deciles = lab.magnitude_deciles(reference, device=source.device)
        flipped = (source.view(-1) >= 0) != (reference.view(-1) >= 0)
        d0[path] = (flipped & (deciles == 0)).nonzero().flatten().cpu()
        d9[path] = (flipped & (deciles == 9)).nonzero().flatten().cpu()
        previous_hard = module.hard_eval
        try:
            module.hard_eval = True
            scales_sq[path] = module.scales().flatten().double().square().cpu()
        finally:
            module.hard_eval = previous_hard
        scales[path] = module._base_scales().flatten().cpu()
        sources[path] = source

    def evaluate():
        return lab.evaluate(
            student, None, windows, teacher_hidden, device=args.device, vocab_size=len(teacher_head),
            batch_size=args.eval_batch_size, chunk_positions=args.kl_chunk_positions, hard=True,
            teacher_head_weight=teacher_head,
        )["sink_kl"]

    base_kl = evaluate()

    def trial(tensors, selection, *, zero=False):
        with temporary_entries(tensors, selection, zero=zero):
            return evaluate()

    total_d9 = sum(map(len, d9.values()))
    total_d0 = sum(map(len, d0.values()))
    count_d9 = min(args.revert_count, total_d9)
    count_d0 = min(count_d9, total_d0)
    d9_sample = split_pool_selection(d9, torch.randperm(total_d9, generator=rng)[:count_d9])
    d0_count_sample = split_pool_selection(d0, torch.randperm(total_d0, generator=rng)[:count_d0])
    energy_d9 = edit_energy(scales_sq, d9_sample, entries_per_group=group_size, factor=4)
    energy_d0_count = edit_energy(scales_sq, d0_count_sample, entries_per_group=group_size, factor=4)

    shuffled = torch.randperm(total_d0, generator=rng)
    count_d0_energy = 0
    if energy_d9 > 0 and total_d0:
        energies = torch.cat([scales_sq[path][indices // group_size] for path, indices in d0.items()])
        cumulative = energies[shuffled].mul_(4).cumsum_(0)
        count_d0_energy = min(int(torch.searchsorted(cumulative, energy_d9)) + 1, total_d0)
    d0_energy_sample = split_pool_selection(d0, shuffled[:count_d0_energy])
    energy_d0_energy = edit_energy(scales_sq, d0_energy_sample, entries_per_group=group_size, factor=4)

    kl_d9 = trial(sources, d9_sample)
    kl_d0_count = trial(sources, d0_count_sample)
    kl_d0_energy = trial(sources, d0_energy_sample)
    delta_d9, delta_count, delta_energy = (kl - base_kl for kl in (kl_d9, kl_d0_count, kl_d0_energy))
    rate_d9 = delta_d9 / energy_d9 if energy_d9 else None
    rate_d0 = delta_energy / energy_d0_energy if energy_d0_energy else None
    revert = dict(
        total_flipped_d9=total_d9, total_flipped_d0=total_d0, count_d9=count_d9, count_d0_count=count_d0,
        count_d0_energy=count_d0_energy, kl_d9=kl_d9, kl_d0_count=kl_d0_count, kl_d0_energy=kl_d0_energy,
        delta_kl_d9=delta_d9, delta_kl_d0_count=delta_count, delta_kl_d0_energy=delta_energy,
        energy_d9=energy_d9, energy_d0_count=energy_d0_count, energy_d0_energy=energy_d0_energy,
        delta_kl_per_energy=dict(d9=rate_d9, d0_energy=rate_d0,
                                 d9_over_d0=rate_d9 / rate_d0 if rate_d9 is not None and rate_d0 else None),
    )

    q1, random = {}, {}
    for path, scale in scales.items():
        count = len(scale) // 4
        q1[path] = scale.argsort(stable=True)[:count]
        random[path] = torch.randperm(len(scale), generator=rng)[:count]
    s0 = {path: module.s0 for path, module in modules.items()}
    total_fro_sq = math.fsum(float(value.sum()) for value in scales_sq.values()) * group_size
    kl_q1 = trial(s0, q1, zero=True)
    kl_rand25 = trial(s0, random, zero=True)
    frob_q1 = edit_energy(scales_sq, q1, entries_per_group=1, factor=group_size)
    frob_random = edit_energy(scales_sq, random, entries_per_group=1, factor=group_size)
    quartile = dict(kl_q1=kl_q1, kl_rand25=kl_rand25, delta_kl_q1=kl_q1 - base_kl,
                    delta_kl_rand25=kl_rand25 - base_kl,
                    frac_fro_sq_q1=frob_q1 / total_fro_sq if total_fro_sq else None,
                    frac_fro_sq_rand25=frob_random / total_fro_sq if total_fro_sq else None)

    restored_kl = evaluate()
    restored_delta = abs(restored_kl - base_kl)
    if restored_delta != 0.0:
        raise AssertionError(f"Perturbation restore changed KL from {base_kl} to {restored_kl}")
    return dict(base_kl=base_kl, restored_kl=restored_kl, restored_abs_delta=restored_delta,
                n_tokens=sum(len(ids) * (ids.size(1) - 1) for ids in windows.values()),
                seqs_per_domain={domain: len(ids) for domain, ids in windows.items()},
                layers=layer_indices(student, args.revert_layers), d9_vs_d0_revert=revert,
                scale_quartile_zero=quartile)


def candidate_weight(lab, model, path, gguf_weight):
    if gguf_weight is not None:
        return gguf_weight(path)
    module = model.get_submodule(path)
    if isinstance(module, lab.Q10Linear):
        return module.effective_weight(dtype=torch.float32)
    return module.weight.float()


@torch.no_grad()
def measure(lab, fwht, make_teacher, windows, tokenizer, factories, args, *, vocab_size):
    device = args.device
    batch_size, chunk_size = args.eval_batch_size, args.kl_chunk_positions
    teacher = make_teacher().eval().to(device)
    teacher_head = teacher.lm_head.weight[:vocab_size].detach().clone()
    if len(teacher_head) != vocab_size:
        raise ValueError(f"Teacher head must cover the evaluation vocabulary of {vocab_size}")

    # Keep the original targets for scoring and replace any unembeddable context IDs.
    safe_windows = {domain: ids.masked_fill(ids >= vocab_size, 0) for domain, ids in windows.items()}
    digits = digit_categories(tokenizer, windows["gsm8k_val"])
    teacher_hidden, spikes = cache_hidden(lab, teacher, safe_windows, device=device, batch_size=batch_size)
    report = dict(
        vocab_size=vocab_size, primary=args.primary,
        eval_protocol=dict(seq_len=next(iter(windows.values())).size(1),
                           seqs_per_domain={domain: len(ids) for domain, ids in windows.items()},
                           out_of_vocab_context_ids={domain: int((ids >= vocab_size).sum())
                                                     for domain, ids in windows.items()},
                           out_of_vocab_context_replacement=0, gsm8k_digit_logit_offset=-1),
        models={"teacher": {"quarot": False}},
        t_fit={"teacher": {domain: temperature_fit(teacher_hidden[domain], windows[domain], teacher_head, chunk_size)
                           for domain in TEMP_DOMAINS}},
        residual_spikes={"teacher": spikes}, by_teacher_entropy={}, gsm8k_val_digits={},
    )
    report["readout_r1_tax"] = readout_r1_tax(lab, fwht, teacher_hidden, teacher_head, windows, chunk_size)

    c4 = safe_windows["c4_val"]
    count = min(args.nsr_max_tokens, len(c4) * (c4.size(1) - 1))
    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(c4) * (c4.size(1) - 1), generator=rng)[:count].sort().values
    nsr_paths = projection_paths(teacher, args.nsr_layers, SPECTRAL_PROJECTIONS)
    revert_paths = projection_paths(teacher, args.revert_layers, PROJECTION_PATHS)
    unrot_refs = {path: teacher.get_submodule(path).weight.detach().cpu() for path in revert_paths}
    unrot = nsr_reference(
        activation_samples(lab, teacher, c4, nsr_paths, indices, device=device, batch_size=batch_size), teacher,
    )

    # Save FP32 rotated coefficients before casting the reference backbone back
    # to BF16 for matched forwards and activation recording.
    teacher.float()
    lab.apply_quarot_r1(teacher, inplace=True, wrap_final_norm=False, include_v_o_head_hadamard=True)
    rot_refs = {path: teacher.get_submodule(path).weight.detach().cpu()
                for path in dict.fromkeys((*nsr_paths, *revert_paths))}
    teacher.bfloat16()
    rot = nsr_reference(
        activation_samples(lab, teacher, c4, nsr_paths, indices, device=device, batch_size=batch_size),
        teacher, weights=rot_refs,
    )
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report["nsr"] = dict(sample_tokens=count, seed=args.seed, layers=sorted({int(p.split(".")[2]) for p in nsr_paths}),
                         candidates={})
    for label, frame in (("rtn_unrot", unrot), ("rtn_rot", rot)):
        report["nsr"]["candidates"][label] = nsr_candidate(
            frame, lambda _path, reference: q10_rtn(reference, lab=lab), device,
        )

    for label, load in factories.items():
        print(f"Evaluating {label}", flush=True)
        model, info, gguf_weight = load()
        model = model.to(device).eval()
        report["models"][label] = info
        use_rotation = info["quarot"]

        with lab._evaluation_weights(model, hard=True):
            hidden, spikes = cache_hidden(lab, model, safe_windows, device=device, batch_size=batch_size)
            report["residual_spikes"][label] = spikes
            head = lab.head_weight(model, hidden["c4_val"].dtype)[:vocab_size]
            if len(head) != vocab_size:
                raise ValueError(f"{label} head must cover the evaluation vocabulary of {vocab_size}")
            report["t_fit"][label] = {
                domain: temperature_fit(hidden[domain], windows[domain], head, chunk_size)
                for domain in TEMP_DOMAINS
            }
            exact_head = candidate_weight(lab, model, "lm_head", gguf_weight)[:vocab_size].to(device)
            entropy, digit_report, readout = compare_candidate(
                fwht, hidden, teacher_hidden, head, exact_head, teacher_head, windows, digits,
                rotated=use_rotation, chunk_size=chunk_size,
            )
            del head, exact_head, hidden
            report["by_teacher_entropy"][label] = entropy
            report["gsm8k_val_digits"][label] = digit_report
            report["readout_r1_tax"]["actual_heads"][label] = readout
            report["nsr"]["candidates"][label] = nsr_candidate(
                rot if use_rotation else unrot,
                lambda path, _reference: candidate_weight(lab, model, path, gguf_weight).to(device),
                device,
            )

        if label == args.primary:
            report["perturbations"] = dict(
                primary=label,
                **perturbations(lab, model, safe_windows, teacher_hidden, teacher_head,
                                rot_refs if use_rotation else unrot_refs, args),
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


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


def run(args):
    from transformers import AutoTokenizer

    lab, gguf, quarot = load_lab_stack()
    import run_wave23_gird as baseline

    args.device = torch.device(args.device)
    # The window reader enforces nonnegative integer IDs. The temperature
    # folds count and mask positive IDs outside the scored vocabulary.
    windows = baseline.read_eval_windows(
        args.eval_splits, seq_len=512, per_domain=32, vocab_size=torch.iinfo(torch.int64).max, domains=DOMAINS,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, local_files_only=True)
    factories = {}
    if args.bonsai_gguf is not None:
        factories["bonsai"] = partial(load_bonsai, gguf, args.bonsai_gguf, args.teacher)
    for label, path in args.student:
        factories[label] = partial(load_student, baseline, path, args.teacher)
    with torch.no_grad():
        report = measure(
            lab, quarot.fwht,
            partial(baseline.Qwen3ForCausalLM.from_pretrained, args.teacher,
                    dtype=torch.bfloat16, local_files_only=True),
            windows, tokenizer, factories, args, vocab_size=VOCAB_SIZE,
        )
    report["settings"] = dict(teacher=str(args.teacher), eval_splits=str(args.eval_splits), device=str(args.device),
                              kl_chunk_positions=args.kl_chunk_positions, eval_batch_size=args.eval_batch_size,
                              nsr_layers=args.nsr_layers, nsr_max_tokens=args.nsr_max_tokens, seed=args.seed,
                              revert_layers=args.revert_layers, revert_count=args.revert_count,
                              perturb_seqs_per_domain=args.perturb_seqs_per_domain)
    write_json(args.output, report)
    readout = report["readout_r1_tax"]
    print(f"R1 tax fp16={readout['r1_tax_fp16']['mean']:+.6f} "
          f"fp32={readout['r1_tax_fp32']['mean']:+.6f} FWHT KL={readout['fwht_sanity_kl']:.3g}")
    for label, domains in report["t_fit"].items():
        temps = " ".join(f"{domain} ΔNLL={row['delta_nll']:+.5f}" for domain, row in domains.items())
        spikes = [row["tok0_spike"] for row in report["residual_spikes"][label].values()
                  if row["tok0_spike"] is not None]
        if spikes:
            temps += f" max token-0 spike={max(spikes):.2f}×"
        if label in readout["actual_heads"]:
            temps += f" readout KL={readout['actual_heads'][label]['mean']:.5f}"
            digits = report["gsm8k_val_digits"][label]["result_digit"]
            if digits["count"]:
                temps += f" result-digit KL={digits['mean_kl']:.5f}"
        print(f"{label}: {temps}")
    pert = report["perturbations"]
    revert, zero = pert["d9_vs_d0_revert"], pert["scale_quartile_zero"]
    print(f"{args.primary}: baseline KL={pert['base_kl']:.6f} "
          f"d9 revert Δ={revert['delta_kl_d9']:+.5f} Q1 zero Δ={zero['delta_kl_q1']:+.5f} "
          f"restored Δ={pert['restored_abs_delta']:.1f}")
    print(args.output)
    return report


def layer_list(value):
    try:
        layers = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated nonnegative layer indices") from exc
    if min(layers) < 0:
        raise argparse.ArgumentTypeError("Layer indices must be nonnegative")
    return layers


def student_spec(value):
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or label != label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Expected --student LABEL=PATH")
    if label in ("teacher", "bonsai", "rtn_unrot", "rtn_rot"):
        raise argparse.ArgumentTypeError(f"{label!r} is a reserved model label")
    return label, Path(path)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--student", type=student_spec, action="append", default=[])
    parser.add_argument("--primary")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kl-chunk-positions", type=positive_int, default=512)
    parser.add_argument("--eval-batch-size", type=positive_int, default=4)
    parser.add_argument("--nsr-layers", type=layer_list, default=(0, 14, 27))
    parser.add_argument("--nsr-max-tokens", type=positive_int, default=4096)
    parser.add_argument("--revert-layers", type=layer_list, default=(0, 7, 14, 21, 27))
    parser.add_argument("--revert-count", type=positive_int, default=50_000)
    parser.add_argument("--perturb-seqs-per-domain", type=positive_int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.student]
    if len(labels) != len(set(labels)):
        parser.error("--student labels must be unique")
    if args.primary is None and labels:
        args.primary = labels[0]
    if args.primary is not None and args.primary not in labels:
        parser.error("--primary must name one of the --student labels")
    if args.perturb_seqs_per_domain > 32:
        parser.error("--perturb-seqs-per-domain must be between 1 and 32")
    if not args.self_test and not (args.teacher and args.eval_splits and args.output and labels):
        parser.error("--teacher, --eval-splits, --output and at least one --student are required")
    return args


@torch.no_grad()
def self_test():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    lab, _, quarot = load_lab_stack()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            config = Qwen3Config(
                hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, head_dim=128, vocab_size=512,
                tie_word_embeddings=True, use_cache=False,
            )

            def tiny_teacher():
                # Recreate the same teacher for each model factory.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(123)
                    return Qwen3ForCausalLM(config).to(torch.bfloat16).eval()

            def tiny_student():
                model = quarot.prepare_quarot_student(tiny_teacher(), "hard_ste")
                for path in lab.body_paths(model):
                    latent = model.get_submodule(path).w_lat.view(-1)
                    latent[::7].neg_()
                return model, {"quarot": True}, None

            class ToyTokenizer:
                def decode(self, ids, **_kwargs):
                    return {0: "=", 1: "12", 2: "\n", 3: "3", 4: " word", 5: "\u0662"}.get(ids[0], " x")

            gsm_row = torch.tensor([0, 1, 2, 3, 0, 4, 1, 0, 5, 3])
            windows = {domain: torch.randint(6, 512, (4, len(gsm_row))) for domain in DOMAINS}
            windows["gsm8k_val"] = gsm_row.repeat(4, 1)
            windows["c4_val"][0, -1] = config.vocab_size
            args = parse_args(["--self-test", "--student", "toy=toy.pt", "--revert-count", "24",
                               "--eval-batch-size", "2", "--kl-chunk-positions", "17"])
            args.device = torch.device("cpu")
            report = measure(
                lab, quarot.fwht, tiny_teacher, windows, ToyTokenizer(),
                {"bonsai": lambda: (tiny_teacher(), {"quarot": False}, None), "toy": tiny_student},
                args, vocab_size=config.vocab_size,
            )
            json.dumps(report, allow_nan=False)
            assert abs(report["readout_r1_tax"]["fwht_sanity_kl"]) < 1e-3
            assert report["perturbations"]["restored_abs_delta"] == 0.0
            reverts = report["perturbations"]["d9_vs_d0_revert"]
            assert reverts["count_d9"] == reverts["count_d0_count"] == 24
            assert reverts["delta_kl_d9"] != 0.0 and reverts["delta_kl_d0_count"] != 0.0
            assert reverts["energy_d0_energy"] >= reverts["energy_d9"]
            zeroing = report["perturbations"]["scale_quartile_zero"]
            assert 0 < zeroing["frac_fro_sq_q1"] < zeroing["frac_fro_sq_rand25"] < 1
            assert zeroing["delta_kl_q1"] != 0.0 and zeroing["delta_kl_rand25"] != 0.0
            assert set(report["nsr"]["candidates"]) == {"rtn_unrot", "rtn_rot", "bonsai", "toy"}
            assert set(report["residual_spikes"]["toy"]) == {"L0", "L1"}
            assert report["t_fit"]["teacher"]["c4_val"]["fold_excluded_targets"] == [1, 0]
            assert sum(b["count"] for b in report["by_teacher_entropy"]["toy"]["overall"].values()) == 144
            assert [b["count"] for b in report["gsm8k_val_digits"]["toy"].values()] == [8, 8, 20]

            x = torch.randn(48, 64)
            _, _, vh = torch.linalg.svd(x, full_matrices=False)
            reference = torch.randn(512, 64)
            noise = torch.randn_like(reference)
            isotropic = subspace_metrics(reference + noise, reference, x, vh)
            assert abs(isotropic["by_rank"]["16"]["nsr_r"] - 1.0) < 0.1, isotropic
            # Remove both the leading activation directions and the global
            # component along the part of the reference in that complement.
            top = vh[:16]
            orthogonal_ref = reference - (reference @ top.T) @ top
            orthogonal = noise - (noise @ top.T) @ top
            orthogonal -= (orthogonal * orthogonal_ref).sum() / orthogonal_ref.square().sum() * orthogonal_ref
            shaped = subspace_metrics(reference + orthogonal, reference, x, vh)
            assert shaped["by_rank"]["16"]["nsr_r"] < 1e-8, shaped

            n = 1024
            positive = round(n / (1 + math.exp(-2 / 1.8)))
            ids = torch.tensor([[0] + [1] * positive + [0] * (n - positive)]).repeat(2, 1)
            hidden = torch.ones((2, n + 1, 1), dtype=torch.bfloat16)
            weight = torch.tensor([[0.0], [2.0]], dtype=torch.bfloat16)
            fitted = temperature_fit(hidden, ids, weight, 256)
            assert abs(fitted["t_fit_0"] - 1.8) < 0.1 and abs(fitted["t_fit_1"] - 1.8) < 0.1, fitted
            assert fitted["delta_nll"] > 0, fitted
    finally:
        torch.set_num_threads(threads)
    print("diag_mr8_cus self-test passed")
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
