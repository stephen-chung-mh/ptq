#!/usr/bin/env python3
"""Compare hard students on the fixed Qwen3-1.7B evaluation windows."""

from __future__ import annotations

import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PPL_DOMAINS = ("c4_val", "wikitext2_val")
DOMAINS = (*PPL_DOMAINS, "gsm8k_val", "mmlu_val")
METRICS = ("sink_kl", "nll")
BONSAI_VOCAB_SIZE = 151669
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
SIGN_FLIP_RESAMPLES = 10_000
EXACT_SIGN_FLIP_MAX_ROWS = 16
CHECKPOINT_MODES = ("ctrl_zeroflip", "hard_ste", "squeeze_atanh", "bop2", "prog_dualscale")


def estimate(value, samples, standard_error):
    return dict(estimate=float(value), standard_error=float(standard_error),
                ci95=np.quantile(samples, (0.025, 0.975)).tolist())


def bootstrap_p(samples):
    return float(min(1.0, 2.0 * min(np.mean(samples <= 0), np.mean(samples >= 0))))


def sign_flip_p(values, signs):
    """Use the absolute paired mean and count ties in the two-sided tail."""
    observed = abs(values.sum())
    tolerance = 8 * np.finfo(np.float64).eps * np.abs(values).sum()
    cutoff = observed - tolerance
    simulated = (signs * values).sum(axis=1)
    p_random = (1 + np.count_nonzero(np.abs(simulated) >= cutoff)) / (1 + len(signs))
    # Zero differences only duplicate assignments. Enumerating one of each
    # globally sign-reversed pair gives the same absolute null distribution.
    nonzero = values[values != 0]
    p_exact = None
    if len(nonzero) <= EXACT_SIGN_FLIP_MAX_ROWS:
        sums = nonzero[:1] if len(nonzero) else np.zeros(1)
        for value in nonzero[1:]:
            sums = np.concatenate((sums + value, sums - value))
        p_exact = float(np.mean(np.abs(sums) >= cutoff))
    return dict(p_sign_flip=float(p_random), p_sign_flip_exact=p_exact)


def window_arrays(candidate):
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Expected per-window arrays by domain")
    arrays = {}
    for domain, row in candidate.items():
        arrays[domain] = {}
        for metric in METRICS:
            try:
                values = np.asarray(row[metric], dtype=np.float64)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Missing or invalid per-window {metric} in {domain}") from exc
            if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
                raise ValueError(f"Expected a finite, nonempty per-window {metric} array in {domain}")
            arrays[domain][metric] = values
        if len(arrays[domain]["sink_kl"]) != len(arrays[domain]["nll"]):
            raise ValueError(f"Mismatched window counts for sink_kl and nll in {domain}")
    return arrays


def paired_comparison(a, b, *, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """Resample matched window indices independently within each domain."""
    return _paired_comparison(a, b, windows_per_row=None, seed=seed, resamples=resamples)


def paired_comparison_clustered(a, b, *, windows_per_row=2,
                                seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """Resample entire source rows within each domain, preserving matched windows."""
    if windows_per_row is None:
        raise ValueError("windows_per_row must be a positive integer")
    return _paired_comparison(a, b, windows_per_row=windows_per_row, seed=seed, resamples=resamples)


def _paired_comparison(a, b, *, windows_per_row, seed, resamples):
    if resamples < 2:
        raise ValueError("At least two bootstrap resamples are required")
    a, b = window_arrays(a), window_arrays(b)
    if a.keys() != b.keys():
        raise ValueError("Candidates must have the same evaluation domains")
    clustered = windows_per_row is not None
    rng = np.random.default_rng(seed)
    indices = {}
    row_sizes = {}
    for domain, row in a.items():
        count = len(row["sink_kl"])
        if count != len(b[domain]["sink_kl"]):
            raise ValueError(f"Mismatched window counts between candidates in {domain}")
        size = windows_per_row.get(domain) if isinstance(windows_per_row, dict) else windows_per_row
        size = size if clustered else 1
        if type(size) is not int or size < 1:
            raise ValueError(f"windows_per_row must be a positive integer in {domain}")
        if count % size:
            raise ValueError(f"{domain} has {count} windows, not divisible by windows_per_row={size}")
        row_sizes[domain] = size
        units = count // size
        indices[domain] = rng.integers(units, size=(resamples, units))

    if clustered:
        sign_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        signs = {domain: 2 * sign_rng.integers(0, 2, size=(SIGN_FLIP_RESAMPLES, draw.shape[1]),
                                               dtype=np.int8) - 1 for domain, draw in indices.items()}
        macro_signs = np.concatenate(list(signs.values()), axis=1)
    by_domain = {domain: {} for domain in a}
    macro = {}
    for metric in METRICS:
        means, variances, bootstrap_means, macro_diffs = [], [], [], []
        total_wins = 0
        for domain, draw in indices.items():
            x, y = a[domain][metric], b[domain][metric]
            diff = x - y
            if clustered:
                diff = diff.reshape(-1, row_sizes[domain]).mean(axis=1)
                y = y.reshape(-1, row_sizes[domain]).mean(axis=1)
            mean = diff.mean()
            variance = diff.var(ddof=1) / len(diff) if len(diff) > 1 else 0.0
            bootstrap = diff[draw].mean(axis=1)
            wins = int(np.count_nonzero(diff < 0))
            result = dict(**estimate(mean, bootstrap, math.sqrt(variance)), p_two_sided=bootstrap_p(bootstrap))
            if clustered:
                result.update(rows_won=wins, n_rows=len(diff), row_win_rate=wins / len(diff),
                              **sign_flip_p(diff, signs[domain]))
                # A macro draw gives equal weight to each domain mean.
                macro_diffs.append(diff / len(diff))
            else:
                result.update(wins=wins, windows=len(diff))
            by_domain[domain][metric] = result
            means.append(mean)
            variances.append(variance)
            bootstrap_means.append(bootstrap)
            total_wins += wins
            if metric == "nll" and domain in PPL_DOMAINS:
                ratio = np.exp(bootstrap)
                delta = np.exp(y[draw].mean(axis=1)) * np.expm1(bootstrap)
                by_domain[domain].update(
                    ppl_ratio=estimate(np.exp(mean), ratio, ratio.std(ddof=1)),
                    ppl_delta=estimate(np.exp(y.mean()) * np.expm1(mean), delta, delta.std(ddof=1)),
                )
        bootstrap = np.mean(bootstrap_means, axis=0)
        total = sum(draw.shape[1] for draw in indices.values())
        result = dict(**estimate(np.mean(means), bootstrap, math.sqrt(sum(variances)) / len(means)),
                      p_two_sided=bootstrap_p(bootstrap))
        if clustered:
            result.update(rows_won=total_wins, n_rows=total, row_win_rate=total_wins / total,
                          **sign_flip_p(np.concatenate(macro_diffs), macro_signs))
        else:
            result.update(wins=total_wins, windows=total)
        macro[metric] = result
    return dict(by_domain=by_domain, macro=macro)


def split_sequence_arrays(payload, receipt):
    kl, nll = (payload.get(key) for key in ("sequence_kl", "sequence_nll"))
    if isinstance(kl, dict) and isinstance(nll, dict):
        if kl.keys() != nll.keys():
            raise ValueError("sequence_kl and sequence_nll must cover the same domains")
        return {domain: dict(sink_kl=values, nll=nll[domain]) for domain, values in kl.items()}
    if not isinstance(kl, list) or not isinstance(nll, list):
        raise ValueError("Missing per-window arrays: expected by_window or both sequence_kl and sequence_nll")
    if len(kl) != len(nll):
        raise ValueError("Mismatched window counts for sequence_kl and sequence_nll")
    by_domain = payload.get("by_domain", {})
    counts = payload.get("window_counts") or receipt.get("window_counts")
    order = payload.get("domain_order") or receipt.get("domain_order")
    if not order:
        names = list(counts or by_domain)
        if not names and len(kl) == 32 * len(DOMAINS):
            names = list(DOMAINS)
        order = [name for name in DOMAINS if name in names] if set(names) <= set(DOMAINS) else names
    if not counts and order:
        if all("raw_token_count" in by_domain.get(domain, {}) and "token_count" in by_domain[domain]
               for domain in order):
            # The native receipt scores seq_len - 1 positions per window.
            counts = {domain: by_domain[domain]["raw_token_count"] - by_domain[domain]["token_count"]
                      for domain in order}
        elif len(order) == 1 or (tuple(order) == DOMAINS and len(kl) == 32 * len(order)):
            counts = dict.fromkeys(order, len(kl) // len(order))
    if (not order or not isinstance(counts, dict) or len(order) != len(counts)
            or set(order) != counts.keys() or any(type(n) is not int or n < 1 for n in counts.values())
            or sum(counts.values()) != len(kl)):
        raise ValueError("Flat per-window arrays require matching domain order and window counts")
    offset = 0
    by_window = {}
    for domain in order:
        end = offset + counts[domain]
        by_window[domain] = dict(sink_kl=kl[offset:end], nll=nll[offset:end])
        offset = end
    return by_window


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON receipt object")
    return data


def numeric_fields(source, keys):
    return {key: source[key] for key in keys if type(source.get(key)) in (int, float)}


def candidate_receipt(payload, receipt):
    if not isinstance(payload, dict):
        raise ValueError("Expected a candidate object with per-window arrays")
    if "by_window" in payload:
        by_window = payload["by_window"]
    else:
        by_window = split_sequence_arrays(payload, receipt)
    arrays = window_arrays(by_window)
    if any(not domain or any(char in domain for char in "/\\\r\n") for domain in arrays):
        raise ValueError("Use public evaluation domain names")
    candidate = dict(by_window={domain: {metric: values.tolist() for metric, values in row.items()}
                                for domain, row in arrays.items()})
    if payload.get("kind") in ("bonsai_gguf", "lab_checkpoint"):
        candidate["kind"] = payload["kind"]
    if payload.get("mode") in CHECKPOINT_MODES:
        candidate["mode"] = payload["mode"]
    for key in ("use_yarn", "freeze_vocab_signs", "quarot", "quantize_vocab", "unrotated_vocab"):
        if type(payload.get(key)) is bool:
            candidate[key] = payload[key]
    candidate.update(numeric_fields(payload, ("checkpoint_vocab_size", "tokens", "steps")))
    aggregate = payload.get("aggregate", payload)
    metrics = numeric_fields(aggregate, ("sink_kl", "token_count", "c4_ppl", "wt2_ppl"))
    if "by_domain" in aggregate:
        metrics["by_domain"] = {
            domain: numeric_fields(aggregate["by_domain"][domain],
                                   ("sink_kl", "token_count", "raw_token_count", "ppl", "ppl_token_count"))
            for domain in arrays if domain in aggregate["by_domain"]
        }
    if metrics:
        candidate["aggregate"] = metrics
    return candidate


def read_hard_repro(path, name):
    receipt = read_json(path)
    if "candidates" in receipt:
        candidates = receipt["candidates"]
        if not isinstance(candidates, dict) or not candidates:
            raise ValueError("Missing per-window arrays: candidates must be a nonempty object")
        if name in candidates:
            return candidate_receipt(candidates[name], receipt)
        if len(candidates) == 1:
            return candidate_receipt(next(iter(candidates.values())), receipt)
        raise ValueError("A multi-candidate receipt requires a matching candidate name")
    for payload in (receipt, receipt.get("restored_hard"), receipt.get("materialized_hard")):
        if isinstance(payload, dict) and ("by_window" in payload or
                                          ("sequence_kl" in payload and "sequence_nll" in payload)):
            return candidate_receipt(payload, receipt)
    raise ValueError("Missing per-window arrays: expected by_window or both sequence_kl and sequence_nll")


def infer_row_sizes(splits, counts, seq_len):
    """Mirror the chunk selection in read_eval_windows and count selected windows per row."""
    sizes = {}
    for domain, count in counts.items():
        if domain not in splits:
            raise ValueError(f"No evaluation split for {domain}")
        n_rows, row_width = splits[domain].shape
        chunks_per_row = row_width // seq_len
        n_chunks = n_rows * chunks_per_row
        if count > n_chunks:
            raise ValueError(f"{domain} has {count} windows but only {n_chunks} source chunks")
        source_rows = np.arange(count) * n_chunks // count // chunks_per_row
        _, frequencies = np.unique(source_rows, return_counts=True)
        sizes[domain] = int(frequencies[0]) if np.all(frequencies == frequencies[0]) else None
    return sizes


def named_paths(entries, flag, parser):
    paths = {}
    for entry in entries:
        name, _, path = entry.partition("=")
        if not name or not path or name in paths or any(char in name for char in ":/\\\r\n"):
            parser.error(f"{flag} requires unique public NAME=PATH entries with no colon in NAME")
        paths[name] = Path(path)
    return paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--eval-seq-len", type=int)
    parser.add_argument("--eval-vocab-size", type=int, default=BONSAI_VOCAB_SIZE)
    parser.add_argument("--eval-seqs-per-domain", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--kl-chunk-positions", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--bonsai-gguf", type=Path, help="Evaluate the GGUF as the candidate named bonsai.")
    parser.add_argument("--from-receipt", type=Path, help="Recompute comparisons from saved candidate arrays.")
    parser.add_argument("--hard-repro", action="append", default=[], metavar="NAME=PATH",
                        help="Add a saved hard-reproduction candidate without inference.")
    parser.add_argument("--windows-per-row", type=int,
                        help="Override row size for offline arrays (default 2 without split metadata).")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (min(args.eval_seq_len if args.eval_seq_len is not None else 512, args.eval_seqs_per_domain) < 2
            or min(args.eval_vocab_size, args.eval_batch_size, args.kl_chunk_positions) < 1):
        parser.error("Evaluation requires at least two windows per domain, two tokens per window and positive sizes")
    if args.windows_per_row is not None and args.windows_per_row < 1:
        parser.error("--windows-per-row must be positive")
    args.checkpoints = named_paths(args.ckpt, "--ckpt", parser)
    args.hard_repros = named_paths(args.hard_repro, "--hard-repro", parser)
    if args.from_receipt or args.hard_repros:
        if args.checkpoints or args.bonsai_gguf:
            parser.error("Offline receipts cannot be combined with --ckpt or --bonsai-gguf")
    else:
        if not args.checkpoints and not args.bonsai_gguf:
            parser.error("Supply at least one --ckpt, --bonsai-gguf, --from-receipt or --hard-repro")
        if args.bonsai_gguf and ("bonsai" in args.checkpoints or args.eval_vocab_size > BONSAI_VOCAB_SIZE):
            parser.error("--bonsai-gguf requires the name bonsai and a vocabulary covered by Bonsai")
        pair_names(list(args.checkpoints) + (["bonsai"] if args.bonsai_gguf else []), args.compare, parser)
    return args


def pair_names(names, requested, parser=None):
    pairs = list(permutations(names, 2))
    if requested:
        chosen = [tuple(pair.split(":")) for pair in requested]
        if any(pair not in pairs for pair in chosen) or len(chosen) != len(set(chosen)):
            message = "--compare requires unique A:B pairs of distinct candidate names"
            if parser:
                parser.error(message)
            raise ValueError(message)
        return chosen
    return pairs


def evaluate_candidate(student, teacher, windows, teacher_cache, *, device, vocab_size, batch_size, chunk_positions):
    from src.binary17b_lab import evaluate

    metrics = evaluate(student, teacher, windows, teacher_cache, device=device, vocab_size=vocab_size,
                       batch_size=batch_size, chunk_positions=chunk_positions, hard=True,
                       return_sequence_kl=True, return_sequence_nll=True)
    kl, nll = metrics.pop("sequence_kl"), metrics.pop("sequence_nll")
    by_window = {}
    offset = 0
    for domain, rows in windows.items():
        end = offset + len(rows)
        by_window[domain] = dict(sink_kl=kl[offset:end], nll=nll[offset:end])
        offset = end
    return dict(aggregate=metrics, by_window=by_window)


def run_inference(args):
    sys.path.insert(0, str(ROOT))
    import torch
    from transformers import Qwen3ForCausalLM

    from scripts.run_wave23_gird import POOL_DATA, TEACHER, read_eval_windows, restore_checkpoint_student
    from src.binary17b_lab import cache_eval_teacher
    from src.gguf_q10 import load_bonsai_17b_into_qwen3

    torch.set_num_threads(8)
    teacher_path = args.teacher if args.teacher is not None else TEACHER
    splits_path = args.eval_splits if args.eval_splits is not None else POOL_DATA / "binary8b_eval_splits.pt"
    seq_len = args.eval_seq_len or 512
    device = torch.device(args.device)
    windows = read_eval_windows(splits_path, seq_len=seq_len, per_domain=args.eval_seqs_per_domain,
                                vocab_size=args.eval_vocab_size)
    counts = {domain: len(rows) for domain, rows in windows.items()}
    sizes = infer_row_sizes(torch.load(splits_path, map_location="cpu", weights_only=True), counts, seq_len)
    check_row_override(sizes, args.windows_per_row)
    teacher = Qwen3ForCausalLM.from_pretrained(teacher_path, local_files_only=True, dtype=torch.bfloat16)
    if args.eval_vocab_size > teacher.config.vocab_size:
        raise ValueError("The evaluation vocabulary exceeds the teacher vocabulary")
    teacher.to(device).eval().requires_grad_(False)
    teacher_cache = cache_eval_teacher(teacher, windows, device, args.eval_batch_size)
    candidates = {}
    sources = dict(args.checkpoints)
    if args.bonsai_gguf is not None:
        sources["bonsai"] = args.bonsai_gguf
    for name, path in sources.items():
        print(f"Evaluating {name}", flush=True)
        if name == "bonsai" and args.bonsai_gguf is not None:
            student = load_bonsai_17b_into_qwen3(path, teacher_path, use_yarn=False)
            audit = dict(kind="bonsai_gguf", use_yarn=False)
        else:
            student, audit = restore_checkpoint_student(path, teacher_path, max_vocab_size=args.eval_vocab_size,
                                                        hard_eval=True)
            audit["kind"] = "lab_checkpoint"
        metrics = evaluate_candidate(student.to(device), teacher, windows, teacher_cache, device=device,
                                     vocab_size=args.eval_vocab_size, batch_size=args.eval_batch_size,
                                     chunk_positions=args.kl_chunk_positions)
        candidates[name] = candidate_receipt(dict(**audit, **metrics), {})
        del student
    return candidates, counts, sizes


def check_row_override(sizes, override):
    if override is not None and any(size != override for size in sizes.values()):
        raise ValueError("--windows-per-row disagrees with the selected source rows in --eval-splits")


def load_offline(args, receipt):
    candidates = {name: candidate_receipt(payload, receipt) for name, payload in receipt.get("candidates", {}).items()}
    if args.from_receipt and not candidates:
        raise ValueError("--from-receipt requires saved candidates with per-window arrays")
    for name, path in args.hard_repros.items():
        if name in candidates:
            raise ValueError("Duplicate candidate name across --from-receipt and --hard-repro")
        candidates[name] = read_hard_repro(path, name)
    counts = {domain: len(row["sink_kl"]) for domain, row in next(iter(candidates.values()))["by_window"].items()}
    if args.eval_splits:
        import torch

        seq_len = args.eval_seq_len or receipt.get("config", {}).get("eval_seq_len") or 512
        splits = torch.load(args.eval_splits, map_location="cpu", weights_only=True)
        sizes = infer_row_sizes(splits, counts, seq_len)
        check_row_override(sizes, args.windows_per_row)
    else:
        stored = receipt.get("bootstrap_row_clustered", {}).get("windows_per_row", {})
        sizes = {domain: args.windows_per_row or stored.get(domain, 2) for domain in counts}
    return candidates, counts, sizes


def main(argv=None):
    args = parse_args(argv)
    offline = args.from_receipt or args.hard_repros
    receipt = read_json(args.from_receipt) if args.from_receipt else {}
    if offline:
        candidates, counts, sizes = load_offline(args, receipt)
        config = numeric_fields(receipt.get("config", {}), ("eval_seq_len", "eval_vocab_size", "eval_seqs_per_domain",
                                                            "eval_batch_size", "kl_chunk_positions"))
        device = receipt.get("config", {}).get("device")
        if device in ("cpu", "cuda"):
            config["device"] = device
        if args.eval_seq_len is not None:
            config["eval_seq_len"] = args.eval_seq_len
    else:
        candidates, counts, sizes = run_inference(args)
        config = dict(eval_seq_len=args.eval_seq_len or 512, eval_vocab_size=args.eval_vocab_size,
                      eval_seqs_per_domain=args.eval_seqs_per_domain, eval_batch_size=args.eval_batch_size,
                      kl_chunk_positions=args.kl_chunk_positions, device=args.device)
    if any(not name or any(char in name for char in ":/\\\r\n") for name in candidates):
        raise ValueError("Use public candidate labels")
    requested = args.compare
    if not requested and args.from_receipt and not args.hard_repros:
        requested = list(receipt.get("comparisons", {}))
    pairs = pair_names(candidates, requested)
    config["compare"] = [f"{a}:{b}" for a, b in pairs]
    comparisons = {}
    comparisons_row_clustered = {}
    unavailable = [domain for domain, size in sizes.items() if size is None]
    if not unavailable:
        for domain, count in counts.items():
            size = sizes[domain]
            if type(size) is not int or size < 1 or count % size:
                raise ValueError(f"{domain} has {count} windows incompatible with windows_per_row={size}")
    for a, b in pairs:
        left, right = candidates[a]["by_window"], candidates[b]["by_window"]
        pair = f"{a}:{b}"
        comparisons[pair] = paired_comparison(left, right)
        if not unavailable:
            comparisons_row_clustered[pair] = paired_comparison_clustered(left, right, windows_per_row=sizes)
    bootstrap = dict(seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES, method="stratified_paired_percentile")
    bootstrap_row_clustered = dict(bootstrap, method="stratified_paired_row_percentile", windows_per_row=sizes,
                                   sign_flip_resamples=SIGN_FLIP_RESAMPLES,
                                   exact_sign_flip_max_nonzero_rows=EXACT_SIGN_FLIP_MAX_ROWS)
    if unavailable:
        bootstrap_row_clustered.update(unavailable_domains=unavailable, reason="unequal_windows_per_source_row")
    report = dict(config=config, bootstrap=bootstrap, bootstrap_row_clustered=bootstrap_row_clustered,
                  window_counts=counts, candidates=candidates, comparisons=comparisons,
                  comparisons_row_clustered=comparisons_row_clustered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
