#!/usr/bin/env python3
"""Compare hard students on the fixed Qwen3-1.7B evaluation windows."""

from __future__ import annotations

import argparse
from itertools import permutations
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_wave23_gird import read_eval_windows, restore_checkpoint_student, write_report

TEACHER = Path("models/Qwen3-1.7B")
POOL_DATA = Path("data")
from src.binary17b_lab import cache_eval_teacher, evaluate
from src.gguf_q10 import BONSAI_VOCAB_SIZE, load_bonsai_17b_into_qwen3

PPL_DOMAINS = ("c4_val", "wikitext2_val")
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000


def estimate(value, samples, standard_error):
    return dict(estimate=float(value), standard_error=float(standard_error),
                ci95=np.quantile(samples, (0.025, 0.975)).tolist())


def paired_comparison(a, b):
    """Resample matched window indices independently within each domain."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = {domain: rng.integers(len(row["sink_kl"]), size=(BOOTSTRAP_RESAMPLES, len(row["sink_kl"])))
               for domain, row in a.items()}
    by_domain = {domain: {} for domain in a}
    macro = {}
    for metric in ("sink_kl", "nll"):
        means, variances, bootstrap_means, total_wins = [], [], [], 0
        for domain, draw in indices.items():
            x, y = (np.asarray(candidate[domain][metric], dtype=np.float64) for candidate in (a, b))
            diff = x - y
            mean = diff.mean()
            variance = diff.var(ddof=1) / len(diff) if len(diff) > 1 else 0.0
            bootstrap = diff[draw].mean(axis=1)
            wins = int(np.count_nonzero(diff < 0))
            by_domain[domain][metric] = dict(**estimate(mean, bootstrap, math.sqrt(variance)), wins=wins,
                                             windows=len(diff))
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
        macro[metric] = dict(**estimate(np.mean(means), np.mean(bootstrap_means, axis=0),
                                        math.sqrt(sum(variances)) / len(means)),
                             wins=total_wins, windows=sum(draw.shape[1] for draw in indices.values()))
    return dict(by_domain=by_domain, macro=macro)


def evaluate_candidate(student, teacher, windows, teacher_cache, *, device, vocab_size, batch_size, chunk_positions):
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--eval-splits", type=Path, default=POOL_DATA / "binary8b_eval_splits.pt")
    parser.add_argument("--eval-seq-len", type=int, default=512)
    parser.add_argument("--eval-vocab-size", type=int, default=BONSAI_VOCAB_SIZE)
    parser.add_argument("--eval-seqs-per-domain", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--kl-chunk-positions", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--bonsai-gguf", type=Path, help="Evaluate the GGUF as the candidate named bonsai.")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (min(args.eval_seq_len, args.eval_seqs_per_domain) < 2
            or min(args.eval_vocab_size, args.eval_batch_size, args.kl_chunk_positions) < 1):
        parser.error("Evaluation requires at least two windows per domain, two tokens per window and positive sizes")
    args.checkpoints = {}
    for candidate in args.ckpt:
        name, _, path = candidate.partition("=")
        if not name or ":" in name or not path or name in args.checkpoints:
            parser.error("--ckpt requires unique NAME=PATH entries with no colon in NAME")
        args.checkpoints[name] = Path(path)
    names = list(args.checkpoints)
    if args.bonsai_gguf is not None:
        if "bonsai" in names or args.eval_vocab_size > BONSAI_VOCAB_SIZE:
            parser.error("--bonsai-gguf requires the name bonsai and a vocabulary covered by Bonsai")
        names.append("bonsai")
    if not names:
        parser.error("Supply at least one --ckpt or --bonsai-gguf")
    pairs = list(permutations(names, 2))
    args.pairs = [tuple(pair.split(":")) for pair in args.compare] if args.compare else pairs
    if any(pair not in pairs for pair in args.pairs) or len(args.pairs) != len(set(args.pairs)):
        parser.error("--compare requires unique A:B pairs of distinct candidate names")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    windows = read_eval_windows(args.eval_splits, seq_len=args.eval_seq_len, per_domain=args.eval_seqs_per_domain,
                                vocab_size=args.eval_vocab_size)
    teacher = Qwen3ForCausalLM.from_pretrained(args.teacher, local_files_only=True, dtype=torch.bfloat16)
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
            student = load_bonsai_17b_into_qwen3(path, args.teacher, use_yarn=False)
            audit = dict(kind="bonsai_gguf", use_yarn=False)
        else:
            student, audit = restore_checkpoint_student(path, args.teacher, max_vocab_size=args.eval_vocab_size,
                                                        hard_eval=True)
            audit["kind"] = "lab_checkpoint"
        metrics = evaluate_candidate(student.to(device), teacher, windows, teacher_cache, device=device,
                                     vocab_size=args.eval_vocab_size, batch_size=args.eval_batch_size,
                                     chunk_positions=args.kl_chunk_positions)
        candidates[name] = dict(path=str(path), **audit, **metrics)
        del student
    comparisons = {f"{a}:{b}": paired_comparison(candidates[a]["by_window"], candidates[b]["by_window"])
                   for a, b in args.pairs}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in ("checkpoints", "pairs")}
    write_report(args.output, dict(config=config, bootstrap=dict(seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES,
                                                                 method="stratified_paired_percentile"),
                                   window_counts={domain: len(rows) for domain, rows in windows.items()},
                                   candidates=candidates, comparisons=comparisons))


if __name__ == "__main__":
    main()
