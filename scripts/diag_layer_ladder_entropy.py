#!/usr/bin/env python3
"""Measure teacher-injection KL and optional source entropy on one GPU."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
from itertools import chain
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from diag_grad_lag_flips import VOCAB_SIZE, load_wave5_helpers, write_json


DEFAULT_CUTS = "none,embed,0,3,6,9,13,17,21,24,26,27"
EVAL_SEQ_LEN = 512
EVAL_SEQS_PER_DOMAIN = 32


def cut_module(model, cut):
    if cut == "embed":
        return model.model.embed_tokens
    if cut >= len(model.model.layers):
        raise ValueError(f"Cut {cut} is outside the model's {len(model.model.layers)} layers")
    return model.model.layers[cut]


def hidden_tensor(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def capture_cuts(modules):
    states = {}

    def capture(cut):
        def hook(_module, _inputs, output):
            states[cut] = hidden_tensor(output)
        return hook

    with ExitStack() as stack:
        for cut, module in modules.items():
            handle = module.register_forward_hook(capture(cut))
            stack.callback(handle.remove)
        yield states


@contextmanager
def inject_at(module, replacement):
    def hook(_module, _inputs, output):
        tensor = replacement.to(dtype=hidden_tensor(output).dtype)
        return (tensor, *output[1:]) if isinstance(output, tuple) else tensor

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def reference_state(hidden, rotation):
    hidden = hidden.float()
    return hidden if rotation is None else rotation(hidden)


def final_hidden(lab, model, ids, bf16_autocast):
    embed = model.model.embed_tokens
    dtype = embed.compute_dtype if isinstance(embed, lab.Q10TiedVocab) else embed.weight.dtype
    # Native BF16 models use the same eager path as rung evaluation.
    autocast = bf16_autocast and ids.is_cuda and dtype != torch.bfloat16
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=autocast):
        return lab.final_hidden(model, ids)


def project_logits(hidden, weight):
    # Rung evaluation uses the effective head's dtype for F.linear and FP32
    # logits for softmax. Autocast for backbone forwards must not affect this.
    with torch.autocast(hidden.device.type, enabled=False):
        return F.linear(hidden, weight).float()


def position_chunks(length, count, chunk_size, device):
    for start in range(0, count, chunk_size):
        rows = slice(start, min(start + chunk_size, count))
        positions = torch.arange(rows.start, rows.stop, device=device).remainder(length)
        yield rows, positions


def sink_kl(log_q, p, positions):
    kl = F.kl_div(log_q, p, reduction="none").sum(-1)
    return (kl * (positions != 0)).sum(dtype=torch.float64)


def rung_kl(student_hidden, student_weight, chunk_size, *, teacher_hidden=None, teacher_weight=None,
            probabilities=None):
    length = student_hidden.size(1)
    student_rows = student_hidden.flatten(0, 1)
    teacher_rows = teacher_hidden.flatten(0, 1) if probabilities is None else None
    total = torch.zeros((), device=student_rows.device, dtype=torch.float64)
    for rows, positions in position_chunks(length, len(student_rows), chunk_size, student_rows.device):
        p = (project_logits(teacher_rows[rows], teacher_weight).softmax(-1)
             if probabilities is None else probabilities[rows])
        log_q = project_logits(student_rows[rows], student_weight).log_softmax(-1)
        total += sink_kl(log_q, p, positions)
    return total


def teacher_probabilities(hidden, weight, chunk_size):
    rows = hidden.flatten(0, 1)
    probabilities = torch.empty((len(rows), len(weight)), device=hidden.device, dtype=torch.float32)
    for start in range(0, len(rows), chunk_size):
        tail = slice(start, start + chunk_size)
        probabilities[tail] = project_logits(rows[tail], weight).softmax(-1)
    return probabilities


def residual_moments(student_state, teacher_state, rotation):
    s = student_state[:, 1:].to(torch.float64)
    t = reference_state(teacher_state[:, 1:], rotation).to(torch.float64)
    return torch.stack((s.square().sum(), t.square().sum(), (s * t).sum()))


def bridge_metrics(moment, n_elems, cut):
    sum_s2, sum_t2, sum_st = moment.tolist()
    if sum_t2 <= 0 or not all(math.isfinite(value) for value in (sum_s2, sum_t2, sum_st)):
        raise ValueError(f"Cannot calibrate the RMS bridge at cut {cut}")
    return dict(rms_student=math.sqrt(sum_s2 / n_elems), rms_teacher=math.sqrt(sum_t2 / n_elems),
                rms_ratio=math.sqrt(sum_s2 / sum_t2),
                cos_st=max(-1.0, min(1.0, sum_st / math.sqrt(sum_s2 * sum_t2))) if sum_s2 else None)


def evaluate_ladder(lab, model, teacher, windows, cuts, *, device, vocab_size, batch_size,
                    chunk_size, bf16_autocast, rotation):
    model_cuts = {cut: cut_module(model, cut) for cut in cuts if cut != "none"}
    teacher_cuts = {cut: cut_module(teacher, cut) for cut in model_cuts}
    domain_counts = {domain: len(ids) * (ids.size(1) - 1) for domain, ids in windows.items()}
    n_tokens = sum(domain_counts.values())
    kl = {cut: torch.zeros(len(windows), dtype=torch.float64, device=device) for cut in cuts}
    moments = {cut: torch.zeros(3, dtype=torch.float64, device=device) for cut in model_cuts}
    width = model.config.hidden_size
    teacher_weight = teacher.lm_head.weight[:vocab_size]

    # One clean pass calibrates every bridge and measures the untouched model.
    for index, sequences in enumerate(windows.values()):
        for batch in sequences.split(batch_size):
            ids = batch.to(device)
            with capture_cuts(teacher_cuts) as teacher_states, capture_cuts(model_cuts) as model_states:
                t = final_hidden(lab, teacher, ids, bf16_autocast)
                s = final_hidden(lab, model, ids, bf16_autocast)
            for cut in model_cuts:
                moments[cut] += residual_moments(model_states[cut], teacher_states[cut], rotation)
            model_states.clear()
            teacher_states.clear()
            if "none" in kl:
                weight = lab.head_weight(model, s.dtype)[:vocab_size]
                kl["none"][index] += rung_kl(s, weight, chunk_size, teacher_hidden=t,
                                             teacher_weight=teacher_weight)

    bridges = {cut: bridge_metrics(moment, n_tokens * width, cut) for cut, moment in moments.items()}
    if model_cuts:
        for index, sequences in enumerate(windows.values()):
            for batch in sequences.split(batch_size):
                ids = batch.to(device)
                with capture_cuts(teacher_cuts) as teacher_states:
                    t = final_hidden(lab, teacher, ids, bf16_autocast)
                probabilities = teacher_probabilities(t, teacher_weight, chunk_size)
                for cut, module in model_cuts.items():
                    replacement = reference_state(teacher_states.pop(cut), rotation) * bridges[cut]["rms_ratio"]
                    with inject_at(module, replacement):
                        s = final_hidden(lab, model, ids, bf16_autocast)
                    weight = lab.head_weight(model, s.dtype)[:vocab_size]
                    kl[cut][index] += rung_kl(s, weight, chunk_size, probabilities=probabilities)
                del probabilities

    rows = []
    previous = None
    for cut in cuts:
        domain_sums = kl[cut].tolist()
        mean = math.fsum(domain_sums) / n_tokens
        by_domain = {domain: value / count for (domain, count), value
                     in zip(domain_counts.items(), domain_sums, strict=True)}
        bridge = bridges.get(cut, dict.fromkeys(("rms_student", "rms_teacher", "rms_ratio", "cos_st")))
        rows.append(dict(cut=cut, mean_kl=mean, by_domain=by_domain,
                         delta_from_prev_kl=None if previous is None or cut == "none" else previous - mean,
                         **bridge, n_tokens=n_tokens))
        previous = mean
    return rows


def read_stream_windows(path, schedule, *, block_tokens, start_token, seq_len, per_domain, vocab_size):
    size = path.stat().st_size
    if size % 4 or start_token >= size // 4:
        raise ValueError(f"{path} must contain little-endian uint32 tokens past offset {start_token}")
    end_token = size // 4
    cycle_tokens = len(schedule) * block_tokens
    domains = dict.fromkeys(schedule)
    available = dict.fromkeys(domains, 0)
    chunks = {domain: [] for domain in domains}
    for cycle_start in range(start_token // cycle_tokens * cycle_tokens, end_token, cycle_tokens):
        blocks = {domain: [] for domain in domains}
        for index, domain in enumerate(schedule):
            lo = cycle_start + index * block_tokens
            hi = min(lo + block_tokens, end_token)
            # Keep the sequence grid relative to the block, including in the first partial cycle.
            skipped = (max(0, start_token - lo) + seq_len - 1) // seq_len
            first = lo + skipped * seq_len
            starts = range(first, hi - seq_len + 1, seq_len)
            if starts:
                blocks[domain].append(starts)
                available[domain] += len(starts)
        for domain, ranges in blocks.items():
            if ranges:
                chunks[domain].append(chain.from_iterable(ranges))
        if min(available.values()) >= per_domain:
            break
    if min(available.values()) < per_domain:
        raise ValueError(f"{path} cannot supply {per_domain} complete sequences per domain: {available}")

    stream = np.memmap(path, dtype="<u4", mode="r")
    windows, spans = {}, {}
    for domain, cycles in chunks.items():
        # Round-robin across cycles while taking consecutive chunks within each cycle.
        pending = deque(cycles)
        offsets = []
        while len(offsets) < per_domain:
            cycle = pending.popleft()
            offset = next(cycle, None)
            if offset is not None:
                offsets.append(offset)
                pending.append(cycle)
        offsets.sort()
        values = np.stack([stream[offset:offset + seq_len] for offset in offsets]).astype(np.int64)
        if values.max() >= vocab_size:
            raise ValueError(f"{domain} stream sample includes IDs outside the evaluation vocabulary")
        windows[domain] = torch.from_numpy(values)
        spans[domain] = [offsets[0], offsets[-1] + seq_len]
    return windows, spans


def source_totals(ids, student_hidden, student_weight, teacher_hidden, teacher_weight, chunk_size):
    length = ids.size(1)
    labels = ids.roll(-1, dims=1).flatten()
    s = student_hidden.flatten(0, 1)
    t = teacher_hidden.flatten(0, 1)
    totals = torch.zeros(4, device=ids.device, dtype=torch.float64)
    for rows, positions in position_chunks(length, len(s), chunk_size, ids.device):
        logits_t = project_logits(t[rows], teacher_weight)
        p = logits_t.softmax(-1)
        log_p = logits_t.log_softmax(-1)
        log_q = project_logits(s[rows], student_weight).log_softmax(-1)
        entropy = -(p * log_p).sum(-1)
        totals[0] += (entropy * (positions != 0)).sum(dtype=torch.float64)
        totals[1] += sink_kl(log_q, p, positions)
        target = labels[rows, None]
        valid = positions < length - 1
        totals[2] -= (log_p.gather(-1, target).squeeze(-1) * valid).sum(dtype=torch.float64)
        totals[3] -= (log_q.gather(-1, target).squeeze(-1) * valid).sum(dtype=torch.float64)
    return totals


def source_metrics(totals, n_seqs, n_tokens, span):
    entropy, kl, teacher_nll, student_nll = (value / n_tokens for value in totals.tolist())
    return dict(teacher_entropy_nats=entropy, teacher_nll_nats=teacher_nll, teacher_ppl=math.exp(teacher_nll),
                student_kl_nats=kl, student_nll_nats=student_nll, student_ppl=math.exp(student_nll),
                kl_over_entropy=kl / entropy if entropy > 0 else None,
                n_seqs=n_seqs, n_tokens=n_tokens, token_span=span)


def evaluate_sources(lab, student, teacher, windows, spans, *, device, vocab_size, batch_size,
                     chunk_size, bf16_autocast):
    results = {}
    teacher_weight = teacher.lm_head.weight[:vocab_size]
    for domain, sequences in windows.items():
        totals = torch.zeros(4, device=device, dtype=torch.float64)
        for batch in sequences.split(batch_size):
            ids = batch.to(device)
            t = final_hidden(lab, teacher, ids, bf16_autocast)
            s = final_hidden(lab, student, ids, bf16_autocast)
            weight = lab.head_weight(student, s.dtype)[:vocab_size]
            totals += source_totals(ids, s, weight, t, teacher_weight, chunk_size)
        results[domain] = source_metrics(totals, len(sequences), sequences.numel() - len(sequences), spans[domain])
    return results


def print_ladder(student, bonsai, excess):
    def fmt(value):
        return f"{value:.6f}" if value is not None else "-"

    print(f"{'cut':>5} {'student_kl':>12} {'delta':>12} {'bonsai_kl':>12} "
          f"{'excess':>12} {'rms_ratio':>12} {'cos_st':>12}")
    for row in student:
        cut = row["cut"]
        values = (row["mean_kl"], row["delta_from_prev_kl"], bonsai.get(cut), excess.get(cut),
                  row["rms_ratio"], row["cos_st"])
        print(f"{str(cut):>5}" + "".join(f" {fmt(value):>12}" for value in values))


@torch.inference_mode()
def run(args):
    baseline, wave5 = load_wave5_helpers()
    from src.gguf_q10 import load_bonsai_17b_into_qwen3
    from src.quarot_q10 import fwht

    lab = wave5.lab
    device = torch.device("cuda")
    per_domain = min(args.max_seqs_per_domain or EVAL_SEQS_PER_DOMAIN, EVAL_SEQS_PER_DOMAIN)
    windows = baseline.read_eval_windows(args.eval_splits, seq_len=EVAL_SEQ_LEN, per_domain=per_domain,
                                         vocab_size=VOCAB_SIZE)
    if args.stream_tokens is not None:
        stream_windows, spans = read_stream_windows(
            args.stream_tokens, args.stream_schedule, block_tokens=args.stream_block_tokens,
            start_token=args.stream_start_token, seq_len=args.stream_seq_len,
            per_domain=args.stream_seqs_per_domain, vocab_size=VOCAB_SIZE,
        )
    kwargs = dict(device=device, vocab_size=VOCAB_SIZE, batch_size=args.eval_batch_size,
                  chunk_size=args.kl_chunk_positions, bf16_autocast=args.bf16_autocast)
    teacher = baseline.Qwen3ForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, local_files_only=True)
    teacher.eval().to(device)
    if teacher.lm_head.weight.size(0) < VOCAB_SIZE:
        raise ValueError(f"Teacher head must cover {VOCAB_SIZE} tokens")
    student, ancestry = baseline.restore_checkpoint_student(
        args.checkpoint, args.teacher, freeze_vocab_signs=True, hard_eval=True,
    )
    if ancestry["mode"] != "hard_ste" or ancestry["checkpoint_vocab_size"] < VOCAB_SIZE:
        raise ValueError(f"Expected a hard-STE checkpoint covering {VOCAB_SIZE} tokens: {ancestry}")
    student.eval().to(device)
    report = dict(settings={key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items() if key != "self_test"},
                  vocab_size=VOCAB_SIZE)
    # As in the Wave 5 rung loop, the training fast-STE patches are out of scope.
    with lab._evaluation_weights(student, hard=True):
        student_rows = evaluate_ladder(lab, student, teacher, windows, args.cut_points,
                                       rotation=fwht if ancestry["quarot"] else None, **kwargs)
        if args.stream_tokens is not None:
            report["source_entropy"] = evaluate_sources(lab, student, teacher, stream_windows, spans, **kwargs)
    report["student"] = dict(model_info=dict(checkpoint=str(args.checkpoint), ancestry=ancestry,
                                             quarot=ancestry["quarot"]), cut_points=student_rows)
    del student
    torch.cuda.empty_cache()

    bonsai_kl, excess = {}, {}
    if args.bonsai_gguf is not None:
        bonsai = load_bonsai_17b_into_qwen3(args.bonsai_gguf, args.teacher, use_yarn=False, dtype=torch.bfloat16)
        bonsai.eval().to(device)
        bonsai_rows = evaluate_ladder(lab, bonsai, teacher, windows, args.cut_points, rotation=None, **kwargs)
        report["bonsai"] = dict(model_info=dict(gguf_path=str(args.bonsai_gguf), quarot=False, use_yarn=False),
                                cut_points=bonsai_rows)
        bonsai_kl = {row["cut"]: row["mean_kl"] for row in bonsai_rows}
        excess = {row["cut"]: row["mean_kl"] - bonsai_kl[row["cut"]] for row in student_rows}
        report["excess_over_bonsai"] = excess
    write_json(args.output, report)
    print_ladder(student_rows, bonsai_kl, excess)


@torch.inference_mode()
def self_test():
    baseline, wave5 = load_wave5_helpers()
    from src.quarot_q10 import fwht, rotate_qwen3_residual

    class TupleOutput(torch.nn.Module):
        def forward(self, tensor):
            return tensor, None

    tensor = torch.zeros(2, 3)
    replacement = torch.ones_like(tensor, dtype=torch.float64)
    for module in (torch.nn.Identity(), TupleOutput()):
        with inject_at(module, replacement):
            result = module(tensor)
            assert torch.equal(hidden_tensor(result), replacement.float())
            assert hidden_tensor(result).dtype == tensor.dtype
            if isinstance(module, TupleOutput):
                assert isinstance(result, tuple) and result[1:] == (None,)
            else:
                assert isinstance(result, torch.Tensor)
        assert hidden_tensor(module(tensor)) is tensor

    torch.manual_seed(124)
    config = baseline.Qwen3Config(
        num_hidden_layers=2, hidden_size=32, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, intermediate_size=64, vocab_size=64, tie_word_embeddings=True, rms_norm_eps=1e-12,
    )
    teacher = baseline.Qwen3ForCausalLM(config).eval()
    student = rotate_qwen3_residual(teacher).eval()
    cascade = 50.0
    student.model.embed_tokens.weight.mul_(cascade)
    for layer in student.model.layers:
        layer.self_attn.o_proj.weight.mul_(cascade)
        layer.mlp.down_proj.weight.mul_(cascade)
    student.model.norm.norm.weight.div_(cascade)
    windows = {"tiny": torch.randint(0, config.vocab_size, (4, 7))}
    rows = evaluate_ladder(wave5.lab, student, teacher, windows, ("none", "embed", 0, 1),
                           device=torch.device("cpu"), vocab_size=64, batch_size=2, chunk_size=4,
                           bf16_autocast=False, rotation=fwht)
    for row in rows:
        assert abs(row["mean_kl"]) < 1e-6, row
        if row["cut"] != "none":
            assert row["cos_st"] > 0.999999, row
            assert math.isclose(row["rms_ratio"], cascade, rel_tol=1e-6), row

    ids = torch.tensor([[0, 1, 0, 1]])
    t = torch.tensor([[[0.8, 0.2], *([[0.75, 0.25]] * 3)]]).log()
    s = torch.tensor([[[0.1, 0.9], *([[0.5, 0.5]] * 3)]]).log()
    weight = torch.eye(2)
    metrics = source_metrics(source_totals(ids, s, weight, t, weight, 3), 1, 3, [0, 4])
    entropy = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
    kl = math.log(2) - entropy
    teacher_nll = -(math.log(0.2) + math.log(0.75) + math.log(0.25)) / 3
    student_nll = -(math.log(0.9) + 2 * math.log(0.5)) / 3
    for key, target in dict(teacher_entropy_nats=entropy, student_kl_nats=kl, kl_over_entropy=kl / entropy,
                            teacher_nll_nats=teacher_nll, student_nll_nats=student_nll,
                            teacher_ppl=math.exp(teacher_nll), student_ppl=math.exp(student_nll)).items():
        assert math.isclose(metrics[key], target, abs_tol=1e-6), (key, metrics[key], target)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "tokens.bin"
        schedule = ("a", "b", "a")
        block = 9
        values = np.arange(3 * len(schedule) * block, dtype="<u4")
        values.tofile(path)
        sampled, spans = read_stream_windows(path, schedule, block_tokens=block, start_token=5,
                                             seq_len=4, per_domain=4, vocab_size=128)
        for domain, sequences in sampled.items():
            starts = sequences[:, 0].tolist()
            ends = sequences[:, -1].tolist()
            assert len(starts) == 4 and len({start // (len(schedule) * block) for start in starts}) == 2
            assert spans[domain] == [starts[0], ends[-1] + 1]
            assert starts[0] >= 5 and all(a < b for a, b in zip(ends, starts[1:]))
            for start, end in zip(starts, ends, strict=True):
                assert start // block == end // block
                assert schedule[(start // block) % len(schedule)] == domain
        assert sampled["a"][0, 0].item() == 18

        report_path = root / "report.json"
        write_json(report_path, {"run": 1})
        write_json(report_path, {"run": 2})
        try:
            write_json(report_path, {"run": math.nan})
        except ValueError:
            pass
        else:
            raise AssertionError("Atomic writer accepted a non-finite value")
        assert json.loads(report_path.read_text(encoding="utf-8")) == {"run": 2}
        assert not list(root.glob("report.json.*.tmp"))
    print("Self-test passed")


def parse_cuts(value):
    try:
        cuts = tuple(token if token in ("none", "embed") else int(token)
                     for token in (piece.strip() for piece in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use none, embed, or nonnegative layer indices") from exc
    if len(set(cuts)) != len(cuts) or any(isinstance(cut, int) and cut < 0 for cut in cuts):
        raise argparse.ArgumentTypeError("Cut points must be unique and layer indices nonnegative")
    return cuts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--eval-splits", type=Path)
    parser.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("diag_layer_ladder_entropy.json"))
    parser.add_argument("--cut-points", type=parse_cuts, default=DEFAULT_CUTS)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--kl-chunk-positions", type=int, default=512)
    parser.add_argument("--max-seqs-per-domain", type=int)
    parser.add_argument("--bf16-autocast", action=argparse.BooleanOptionalAction, default=True,
                        help="Allow BF16 autocast for backbones outside native BF16")
    parser.add_argument("--stream-tokens", type=Path)
    parser.add_argument("--stream-schedule", help="Comma-separated domain labels in one cycle")
    parser.add_argument("--stream-block-tokens", type=int, default=8192)
    parser.add_argument("--stream-start-token", type=int, default=0)
    parser.add_argument("--stream-seq-len", type=int, default=512)
    parser.add_argument("--stream-seqs-per-domain", type=int, default=32)
    parser.add_argument("--self-test", action="store_true", help="Run tiny synthetic CPU checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return
    if any(path is None for path in (args.checkpoint, args.teacher, args.eval_splits)):
        parser.error("--checkpoint, --teacher, and --eval-splits are required")
    if min(args.eval_batch_size, args.kl_chunk_positions) < 1 or (
            args.max_seqs_per_domain is not None and args.max_seqs_per_domain < 1):
        parser.error("Evaluation batch, chunk and sample counts must be positive")
    if args.stream_tokens is not None:
        args.stream_schedule = tuple(label.strip() for label in (args.stream_schedule or "").split(","))
        if not all(args.stream_schedule):
            parser.error("--stream-tokens requires --stream-schedule with nonempty domain labels")
        if not 2 <= args.stream_seq_len <= args.stream_block_tokens:
            parser.error("--stream-seq-len must be at least 2 and fit in one stream block")
        if args.stream_start_token < 0 or args.stream_seqs_per_domain < 1:
            parser.error("The stream start must be nonnegative and sample count positive")
    output = args.output.resolve()
    inputs = (args.checkpoint, args.eval_splits, args.bonsai_gguf, args.stream_tokens)
    if output.is_relative_to(args.teacher.resolve()) or any(output == p.resolve() for p in inputs if p):
        parser.error("--output must be separate from the model and evaluation inputs")
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Evaluation requires a single CUDA process")
    run(args)


if __name__ == "__main__":
    main()
