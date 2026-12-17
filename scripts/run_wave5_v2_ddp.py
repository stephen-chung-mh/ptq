#!/usr/bin/env python3
"""Run the Wave 5 hard-STE, Binary-Muon and GIRD training path."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from functools import wraps
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import binary17b_lab as lab, wave23_gird as gird
from src import wave5_fast_ops as fast_ops


class Profile:
    def __init__(self, device):
        self.device = device
        self.events = []
        self.steps = []
        torch.cuda.reset_peak_memory_stats(device)

    def instrument(self, owner, name, stage):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            self.events.append((stage, start, end))
            return result

        return patch.object(owner, name, timed)

    @contextmanager
    def record(self):
        with ExitStack() as hooks:
            for owner, function, stage in (
                (lab, "_projected_sink_kl", "kl_loss"),
                (gird, "gird_relational_loss", "gird_loss"),
                (torch.Tensor, "backward", "backward"),
                (lab, "_muon_ns_step", "muon_ns_step"),
                (fast_ops, "fast_muon_step_all", "muon_ns_step"),
                (fast_ops, "synchronize_gradients_coalesced", "grad_sync"),
                (__import__(__name__), "synchronize_gradients", "grad_sync"),
                (lab.Q10Linear, "project_latent", "project_latent"),
                (lab, "renorm_group_rms_", "project_latent"),
            ):
                hooks.enter_context(self.instrument(owner, function, stage))
            for function in ("_forward_with_decoder_states", "final_hidden"):
                teacher = self.instrument(lab, function, "teacher_fwd").new
                student = self.instrument(lab, function, "student_fwd").new

                def forward(*args, teacher=teacher, student=student, **kwargs):
                    implementation = student if torch.is_grad_enabled() else teacher
                    return implementation(*args, **kwargs)

                hooks.enter_context(patch.object(lab, function, forward))
            yield

    def finish_step(self, seconds, count):
        stages = {}
        for name, start, end in self.events:
            stages[name] = stages.get(name, 0.0) + start.elapsed_time(end)
        self.events.clear()
        self.steps.append(dict(seconds=seconds, tokens=count, cuda_ms=stages))

    def summary(self):
        seconds = sum(row["seconds"] for row in self.steps)
        tokens = sum(row["tokens"] for row in self.steps)
        stages = ("student_fwd", "teacher_fwd", "gird_loss", "kl_loss", "backward",
                  "muon_ns_step", "project_latent", "grad_sync")
        return dict(steps=len(self.steps), tokens=tokens, elapsed_train_sec=seconds,
                    tok_per_gpu_hr=3600 * tokens / seconds,
                    mean_cuda_ms={name: sum(row["cuda_ms"].get(name, 0) for row in self.steps) / len(self.steps)
                                  for name in stages},
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device))


def parse_args(argv):
    # Parse the new flags by their full names so existing abbreviations still resolve.
    opt_in_options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    opt_in_options.add_argument("--hysteretic-sign-gate", action="store_true")
    opt_in_options.add_argument("--commit-margin", type=float, default=0.0)
    opt_in_options.add_argument("--circuit-aspect-muon", action="store_true")
    opt_in_options.add_argument("--servo-target-p05", type=float, default=0.0)
    opt_in_options.add_argument("--fp16-scale-ste", action="store_true")
    opt_in_options.add_argument("--quotient-vocab-phi", action="store_true")
    opt_in_options.add_argument("--allow-unfrozen-vocab-signs", action="store_true")
    opt_in_options.add_argument("--unrotate-vocab", action="store_true")
    opt_in_options.add_argument("--unrotate-vocab-init-scale-mult", type=float, default=1.0)
    opt_in_options.add_argument("--ste-scale-power", type=float, default=1.0)
    opt_in_options.add_argument("--ste-scale-power-scope", choices=("all", "mlp", "attn"), default="all")
    opt_in_options.add_argument("--body-scale-max", type=float, default=0.0)
    opt_in_options.add_argument("--body-scale-min", type=float, default=0.0)
    opt_in_options.add_argument(
        "--vocab-lat-lr", type=float, default=0.0,
        help="Explicit LR for rare-token-guarded vocab momentum-SGD (used when --vocab-lat-target-p99-rms == 0).")
    opt_in_options.add_argument("--vocab-lat-beta1", type=float, default=0.80)
    opt_in_options.add_argument(
        "--vocab-lat-target-p99-rms", type=float, default=0.0005,
        help="Target step RMS on the 99th-percentile vocab row (global scalar norm, no per-row division). "
             "Set 0 to use --vocab-lat-lr directly.")
    opt_in_options.add_argument(
        "--vocab-lat-max-row-rms", type=float, default=0.005,
        help="Optional per-row step RMS cap for extreme frequent-token rows; 0 disables.")
    opt_in_options.add_argument("--vocab-lat-fp32-state", action="store_true")
    opt_in_options.add_argument("--vocab-lat-wd", type=float, default=0.0)
    opt_in_options.add_argument("--ns-steps", type=int, default=5)
    opt_in_options.add_argument("--muon-momentum-mode",
                                choices=("legacy_add", "nesterov_lerp", "ema", "nyquist_notch"),
                                default="legacy_add")
    opt_in_options.add_argument("--muon-beta1", type=float, default=None)
    opt_in_options.add_argument("--muon-bias-correct", action="store_true")
    opt_in_options.add_argument("--muon-fp32-state", action="store_true")
    opt_in_options.add_argument(
        "--muon-tail-layers", type=int, default=0,
        help="Number of final transformer layers whose Muon step-size multiplier is overridden by --muon-tail-mult "
             "(replaces --muon-depth-mult).")
    opt_in_options.add_argument(
        "--muon-tail-mult", type=float, default=1.0,
        help="Muon step-size multiplier for the last --muon-tail-layers transformer layers.")
    opt_in_options.add_argument(
        "--muon-tikhonov-c", type=float, default=0.0,
        help="Tikhonov polar damping as a multiple of the MP edge estimated from unbiased gradient noise.")
    opt_in_options.add_argument(
        "--muon-tikhonov-warmup", type=int, default=10,
        help="Initial optimizer steps with lambda=0 while the noise variance EMA warms up.")
    opt_in_options.add_argument("--soft-fwd-t-min", type=float, default=0.0)
    opt_in_options.add_argument("--soft-fwd-t-max", type=float, default=32.0)
    opt_in_options.add_argument("--soft-fwd-melt-frac", type=float, default=0.40)
    opt_in_options.add_argument("--soft-fwd-ramp-frac", type=float, default=0.35)
    opt_in_options.add_argument("--train-offset-tokens", type=int, default=0)
    opt_in_args, rest = opt_in_options.parse_known_args(argv)
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--micro-batch-tokens", type=int, default=4096)
    options.add_argument("--profile-steps", type=int, default=0)
    options.add_argument("--profile-warmup", type=int, default=2)
    options.add_argument("--gird-every", type=int, default=1)
    options.add_argument("--compile-target", action="append", choices=("teacher", "student", "kl", "muon", "gird"),
                         default=[])
    options.add_argument("--bf16-autocast", action="store_true")
    options.add_argument("--expected-initial-hard-kl", type=float)
    options.add_argument("--baseline-profile", action="store_true")
    options.add_argument("--ddp-parity-test", type=Path)
    options.add_argument("--v2-cpu-test", type=Path)
    options.add_argument("--verify-rank-diff", action="store_true")
    options.add_argument("--fused-kl", action="store_true")
    options.add_argument("--fast-hard-ste", action="store_true")
    options.add_argument("--fast-muon", action="store_true")
    options.add_argument("--equal-aspect-muon", action="store_true")
    options.add_argument("--muon-batch-size", type=int, default=16)
    options.add_argument("--shard-muon", action="store_true")
    options.add_argument("--coalesced-sync", action="store_true")
    options.add_argument("--ckpt-layers", type=int, default=-1)
    options.add_argument("--tf32", action="store_true")
    options.add_argument("--save-trunk-checkpoint", type=Path)
    options.add_argument("--log-mobility", dest="log_mobility", action="store_true", default=True)
    options.add_argument("--no-log-mobility", dest="log_mobility", action="store_false")
    options.add_argument("--disk-floor-bytes", type=int, default=50_000_000_000)
    extra, rest = options.parse_known_args(rest)
    vars(extra).update(vars(opt_in_args))
    if not math.isfinite(extra.commit_margin) or extra.commit_margin < 0.0:
        opt_in_options.error("--commit-margin must be finite and nonnegative")
    if not math.isfinite(extra.servo_target_p05) or extra.servo_target_p05 < 0.0:
        opt_in_options.error("--servo-target-p05 must be finite and nonnegative")
    if extra.fp16_scale_ste and not extra.fast_hard_ste:
        options.error("--fp16-scale-ste requires --fast-hard-ste")
    if not math.isfinite(extra.unrotate_vocab_init_scale_mult) or extra.unrotate_vocab_init_scale_mult <= 0.0:
        opt_in_options.error("--unrotate-vocab-init-scale-mult must be finite and positive")
    if not math.isfinite(extra.ste_scale_power) or not 0.0 <= extra.ste_scale_power <= 2.0:
        opt_in_options.error("--ste-scale-power must be finite and in [0.0, 2.0]")
    if extra.ste_scale_power != 1.0 and not extra.fast_hard_ste:
        opt_in_options.error("--ste-scale-power other than 1.0 requires --fast-hard-ste")
    if (not math.isfinite(extra.body_scale_max) or extra.body_scale_max < 0.0
            or not math.isfinite(extra.body_scale_min) or extra.body_scale_min < 0.0):
        opt_in_options.error("--body-scale-max and --body-scale-min must be finite and nonnegative")
    if (extra.body_scale_min > 0.0 and extra.body_scale_max > 0.0
            and extra.body_scale_min > extra.body_scale_max):
        opt_in_options.error("--body-scale-min cannot exceed --body-scale-max")
    for name in ("vocab_lat_lr", "vocab_lat_target_p99_rms", "vocab_lat_max_row_rms", "vocab_lat_wd"):
        if not 0.0 <= getattr(extra, name) < math.inf:
            opt_in_options.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not 0.0 <= extra.vocab_lat_beta1 < 1.0:
        opt_in_options.error("--vocab-lat-beta1 must be finite and in [0.0, 1.0)")
    if extra.allow_unfrozen_vocab_signs:
        if not (extra.fast_muon and extra.fast_hard_ste):
            options.error("--allow-unfrozen-vocab-signs requires --fast-muon and --fast-hard-ste")
        if extra.baseline_profile:
            options.error("--allow-unfrozen-vocab-signs is unavailable with --baseline-profile")
    if extra.ns_steps < 1:
        opt_in_options.error("--ns-steps must be >= 1")
    if extra.muon_tail_layers < 0:
        opt_in_options.error("--muon-tail-layers must be nonnegative")
    if not math.isfinite(extra.muon_tail_mult) or extra.muon_tail_mult <= 0.0:
        opt_in_options.error("--muon-tail-mult must be finite and positive")
    if not math.isfinite(extra.muon_tikhonov_c) or extra.muon_tikhonov_c < 0.0:
        opt_in_options.error("--muon-tikhonov-c must be finite and nonnegative")
    if extra.muon_tikhonov_warmup < 1:
        opt_in_options.error("--muon-tikhonov-warmup must be >= 1")
    if extra.muon_tikhonov_c > 0.0 and (extra.muon_momentum_mode not in ("ema", "nesterov_lerp")
                                       or not extra.muon_bias_correct):
        opt_in_options.error("--muon-tikhonov-c > 0 requires ema or nesterov_lerp with --muon-bias-correct")
    if extra.muon_momentum_mode == "nyquist_notch" and extra.muon_beta1 is not None:
        opt_in_options.error("--muon-beta1 is unused with nyquist_notch")
    if extra.muon_beta1 is not None and (not math.isfinite(extra.muon_beta1)
                                         or not 0.0 <= extra.muon_beta1 < 1.0):
        opt_in_options.error("--muon-beta1 must be finite and in [0.0, 1.0)")
    if extra.muon_bias_correct and extra.muon_momentum_mode in ("legacy_add", "nyquist_notch"):
        opt_in_options.error("--muon-bias-correct requires nesterov_lerp or ema")
    if extra.muon_momentum_mode == "nyquist_notch":
        extra.muon_fp32_state = True
    if not math.isfinite(extra.soft_fwd_t_min) or extra.soft_fwd_t_min < 0.0:
        opt_in_options.error("--soft-fwd-t-min must be finite and nonnegative")
    if extra.soft_fwd_t_min > 0.0:
        if not extra.fast_hard_ste:
            opt_in_options.error("--soft-fwd-t-min requires --fast-hard-ste")
        if not math.isfinite(extra.soft_fwd_t_max) or extra.soft_fwd_t_max < extra.soft_fwd_t_min:
            opt_in_options.error("--soft-fwd-t-max must be finite and >= --soft-fwd-t-min")
        if (not math.isfinite(extra.soft_fwd_melt_frac) or extra.soft_fwd_melt_frac < 0.0
                or not math.isfinite(extra.soft_fwd_ramp_frac) or extra.soft_fwd_ramp_frac < 0.0
                or extra.soft_fwd_melt_frac + extra.soft_fwd_ramp_frac > 1.0):
            opt_in_options.error("Soft-forward melt and ramp fractions must be nonnegative and sum to <= 1")
    if extra.train_offset_tokens < 0:
        opt_in_options.error("--train-offset-tokens must be nonnegative")
    sequence_options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    sequence_options.add_argument("--seq-len", type=int, default=512)
    sequence_options.add_argument("--seq-lens")
    sequence_args, _ = sequence_options.parse_known_args(rest)
    sequence_lengths = (tuple(map(int, sequence_args.seq_lens.split(",")))
                        if sequence_args.seq_lens else (sequence_args.seq_len,))
    if extra.train_offset_tokens and extra.train_offset_tokens % math.lcm(*sequence_lengths):
        opt_in_options.error("--train-offset-tokens must align to the least common multiple of sequence lengths")
    muon_opt_in = (extra.hysteretic_sign_gate or extra.commit_margin > 0.0
                   or extra.circuit_aspect_muon or extra.servo_target_p05 > 0.0
                   or extra.muon_momentum_mode != "legacy_add" or extra.muon_beta1 is not None
                   or extra.muon_bias_correct or extra.muon_fp32_state
                   or extra.muon_tail_layers > 0 or extra.muon_tail_mult != 1.0
                   or extra.muon_tikhonov_c > 0.0)
    extra.fast_muon = extra.fast_muon or muon_opt_in or extra.ns_steps != 5
    if extra.equal_aspect_muon and not extra.fast_muon:
        options.error("--equal-aspect-muon requires --fast-muon")
    if muon_opt_in and extra.baseline_profile:
        options.error("Muon optimizer options are unavailable with --baseline-profile")
    if extra.ddp_parity_test or extra.v2_cpu_test:
        return extra, None
    if extra.equal_aspect_muon and extra.baseline_profile:
        options.error("--equal-aspect-muon is unavailable with --baseline-profile")
    args = baseline.parse_args(rest)
    if args.device != "cuda":
        options.error("Use --ddp-parity-test for CPU verification")
    if args.mode != "hard_ste" or args.lat_opt != "muon_ns" or not args.resume_from:
        options.error("Wave 5 requires hard_ste, muon_ns and a parent checkpoint")
    if not (args.quantize_vocab and args.quarot):
        options.error("Wave 5 requires QuaRot with quantized vocabulary")
    if not args.freeze_vocab_signs and not extra.allow_unfrozen_vocab_signs:
        options.error("Wave 5 requires --freeze-vocab-signs or --allow-unfrozen-vocab-signs")
    if extra.allow_unfrozen_vocab_signs and args.freeze_vocab_signs:
        options.error("--allow-unfrozen-vocab-signs conflicts with --freeze-vocab-signs")
    if (args.layer_wave != "none" or args.pgd_milestones or args.lowrank_ranks or args.bcs_every_tokens
            or args.teacher_bwd_lambda or args.hidden_cos_weight or args.phase2_attn_cos_weight):
        options.error("The Wave 5 trainer supports end-to-end hard STE and GIRD")
    if extra.micro_batch_tokens < max(args.seq_lens) or extra.gird_every < 1:
        options.error("Microbatch must fit the longest sequence and GIRD frequency must be positive")
    if min(extra.profile_steps, extra.profile_warmup, extra.disk_floor_bytes) < 0:
        options.error("Profiling counts and disk floor must be nonnegative")
    if not args.save_checkpoint and not extra.profile_steps:
        options.error("Training requires --save-checkpoint")
    if extra.baseline_profile and not extra.profile_steps:
        options.error("--baseline-profile requires --profile-steps")
    if extra.muon_batch_size < 1 or extra.ckpt_layers < -1:
        options.error("Muon batch size must be positive and ckpt layers must be -1 or nonnegative")
    if extra.shard_muon and not extra.fast_muon:
        options.error("--shard-muon requires --fast-muon")
    return extra, args


def compute_soft_fwd_t(progress, t_min, t_max, melt_frac, ramp_frac) -> float:
    if t_min <= 0.0:
        return 0.0
    if progress < melt_frac:
        return float(t_min)
    if ramp_frac > 0.0 and progress < melt_frac + ramp_frac:
        u = (progress - melt_frac) / ramp_frac
        return float(t_min * ((t_max / t_min) ** u))
    return 0.0


def make_batches(stream, args, extra, offset, count, steps, rank, size, device):
    length = args.seq_lens[steps % len(args.seq_lens)]
    if count % (length * size) or offset % length:
        raise ValueError(f"Step at offset {offset} with {count} tokens cannot be split into {size} rank shards")
    per_rank = count // size
    per_batch = extra.micro_batch_tokens // length
    return stream.batches(getattr(extra, "train_offset_tokens", 0) + offset + rank * per_rank,
                          per_rank, length, per_batch, device)


@torch.no_grad()
def synchronize_gradients(optimizer, size):
    # Divide in FP32 to prevent overflow when summing BF16 gradients. Use
    # a per-tensor scratch buffer so the largest projection sets peak overhead.
    if size > 1:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    grad = param.grad.float()
                    dist.all_reduce(grad)
                    param.grad.copy_(grad.div_(size))


def install_gradient_sync(optimizer, size):
    if size > 1:
        def sync(active, *unused):
            if getattr(active, "_wave5_sync_done", False):
                return
            if active._wave5_coalesced_sync:
                fast_ops.synchronize_gradients_coalesced(active, size)
            else:
                synchronize_gradients(active, size)

        optimizer.register_step_pre_hook(sync)


@torch.no_grad()
def project_quotient_vocab_phi(student, size=1):
    lm_head = getattr(student, "lm_head", None)
    phi = getattr(lm_head, "phi", None)
    if phi is None:
        raise ValueError("--quotient-vocab-phi requires student.lm_head.phi")
    embed_tokens = getattr(getattr(student, "model", None), "embed_tokens", None)
    embed_phi = getattr(embed_tokens, "phi", None)
    if embed_phi is not None and (embed_phi.dtype != phi.dtype or not phi.is_set_to(embed_phi)):
        raise ValueError("--quotient-vocab-phi requires tied lm_head.phi and model.embed_tokens.phi")
    mean_val = phi.detach().mean(dtype=torch.float64)
    if size > 1:
        dist.broadcast(mean_val, src=0)
    phi.sub_(mean_val.to(phi.dtype))


def max_rank_difference(model):
    difference = torch.zeros((), dtype=torch.float32)
    for param in model.parameters():
        initial = param.detach().clone()
        dist.broadcast(initial, src=0)
        difference = torch.maximum(difference, (initial.float() - param.detach().float()).abs().max())
    dist.all_reduce(difference, op=dist.ReduceOp.MAX)
    return difference.item()


def parity_test(output, rank, size):
    if size != 2:
        raise ValueError("Parity test requires two Gloo ranks")
    from types import SimpleNamespace
    from torch import nn

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.embed_tokens = nn.Embedding(128, 128, dtype=torch.bfloat16)
            self.layers = nn.ModuleList(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16) for _ in range(2))
            self.norm = nn.RMSNorm(128, eps=1e-6, dtype=torch.bfloat16)
            self.norm.variance_epsilon = 1e-6

        def forward(self, input_ids, *, use_cache, output_hidden_states=False):
            hidden = self.embed_tokens(input_ids)
            states = [hidden]
            for layer in self.layers:
                hidden = hidden + torch.tanh(layer(hidden))
                states.append(hidden)
            return SimpleNamespace(last_hidden_state=self.norm(hidden), hidden_states=states)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight

    class Stream:
        def batches(self, offset, count, length, per_batch, device):
            return list(torch.arange(offset, offset + count, device=device).reshape(-1, length).split(per_batch))

    torch.manual_seed(1234)
    teacher = Model().eval().requires_grad_(False)
    student = Model()
    for index, layer in enumerate(teacher.model.layers):
        student.model.layers[index] = lab.Q10Linear(layer.weight, "hard_ste", lat_clip=4.0)
    student.model.norm = lab.MultiplicativeRMSNorm(teacher.model.norm)
    student.model.embed_tokens = student.lm_head = lab.Q10TiedVocab(teacher.model.embed_tokens, "ctrl_zeroflip")
    optimizer = lab.make_optimizer(student, lr=0.015, scale_lr=0.0045, norm_lr=0.0022,
                                   lat_opt="muon_ns", muon_rms_scale=0.025)
    install_gradient_sync(optimizer, size)
    optimizer._wave5_coalesced_sync = False
    optimizer._wave5_sync_fn = synchronize_gradients
    generator = torch.Generator().manual_seed(1234)
    ids = torch.randint(0, 128, (512,), generator=generator)
    max_differences = []
    for step in range(4):
        offset = step * 128
        step_batches = make_batches(Stream(), SimpleNamespace(seq_lens=(16, 32)),
                                    SimpleNamespace(micro_batch_tokens=32), offset, 128,
                                    step, rank, size, torch.device("cpu"))
        own = torch.cat(step_batches).flatten()
        gathered = [torch.empty_like(own) for _ in range(size)]
        dist.all_gather(gathered, own)
        assert torch.equal(torch.cat(gathered), torch.arange(offset, offset + 128))
        lab.train_step(student, teacher, [ids[rows] for rows in step_batches], optimizer,
                       vocab_size=128, chunk_positions=32, gird_layers=(0, 1), gird_subsample=8,
                       gird_gram_weight=5.0, gird_cka_weight=1.0, renorm_rho=1.08)
        max_differences.append(max_rank_difference(student))
    if any(value != 0.0 or not math.isfinite(value) for value in max_differences):
        raise AssertionError(max_differences)
    if rank == 0:
        receipt = dict(backend="gloo", model="two-layer Q1_0 fixture", ranks=2, steps=4,
                       seed=1234, tokens=512, repeated_rank_positions=0,
                       max_abs_param_diff=max(max_differences), max_abs_param_diff_by_step=max_differences)
        output.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


def v2_cpu_test(output, rank, size, *, quotient_vocab_phi=False):
    """Small deterministic CPU/Gloo verification used before multi-GPU deployment."""
    if size not in (1, 2):
        raise ValueError("v2 CPU test supports one or two ranks")
    import copy
    from collections import defaultdict
    from types import SimpleNamespace
    import tempfile
    from torch import nn
    from unittest.mock import patch
    from src import binary17b_lab as cpu_lab

    torch.manual_seed(20261214)
    hidden = torch.randn(12, 7, dtype=torch.bfloat16, requires_grad=True)
    teacher_hidden = torch.randn(12, 7, dtype=torch.bfloat16)
    weight = torch.randn(19, 7, dtype=torch.bfloat16, requires_grad=True)
    teacher_weight = torch.randn(19, 7, dtype=torch.bfloat16)
    reference = cpu_lab._ProjectedKL.apply(hidden, weight, teacher_hidden, teacher_weight, 12, 512, 1.0)
    ref_grads = torch.autograd.grad(reference, (hidden, weight), retain_graph=True)
    fused_hidden = hidden.detach().clone().requires_grad_(True)
    fused_weight = weight.detach().clone().requires_grad_(True)
    fused = fast_ops.FusedProjectedKL.apply(fused_hidden, fused_weight, teacher_hidden,
                                            teacher_weight, 12, 512, 1.0)
    fused_grads = torch.autograd.grad(fused, (fused_hidden, fused_weight))
    checks = {
        "projected_kl": float((reference - fused).detach().abs()),
        "projected_grad_hidden": float((ref_grads[0] - fused_grads[0]).abs().max()),
        "projected_grad_weight": float((ref_grads[1] - fused_grads[1]).abs().max()),
    }
    if max(checks.values()) > 1e-4:
        raise AssertionError(checks)

    class QuantizedModule:
        hard_margin_cap = 0.0
        lat_clip = 4.0
        temperature = 1.0
        prog_t = 1.0
        noise_std = 0.0

    module = QuantizedModule()
    source = torch.randn(8, 3, 4, dtype=torch.float32, requires_grad=True)
    scales = torch.rand(8, 3, dtype=torch.float32, requires_grad=True)
    ref_source = source.detach().clone().requires_grad_(True)
    ref_scales = scales.detach().clone().requires_grad_(True)
    ref_weight, _ = cpu_lab._EffectiveWeight.apply(ref_source, ref_scales, None, None, module,
                                                   torch.float32, "hard", None, False, False, None)
    ref_weight.sum().backward()
    with fast_ops.install_fast_ops(cpu_lab, fast_hard_ste=True):
        fast_weight, _ = cpu_lab._EffectiveWeight.apply(source, scales, None, None, module,
                                                        torch.float32, "hard", None, False, False, None)
    fast_weight.sum().backward()
    checks["hard_body_forward"] = float((ref_weight - fast_weight).detach().abs().max())
    checks["hard_body_grad_source"] = float((ref_source.grad - source.grad).abs().max())
    checks["hard_body_grad_scale"] = float((ref_scales.grad - scales.grad).abs().max())
    if max(checks[key] for key in ("hard_body_forward", "hard_body_grad_source", "hard_body_grad_scale")) != 0:
        raise AssertionError(checks)

    tied_source = torch.where(torch.randn(16, 2, 8) >= 0, 1, -1).to(torch.int8)
    tied_ref_scale = torch.rand(16, 2, requires_grad=True)
    tied_fast_scale = tied_ref_scale.detach().clone().requires_grad_(True)
    tied_ref, _ = cpu_lab._EffectiveWeight.apply(tied_source, tied_ref_scale, None, None, module,
                                                 torch.float32, "hard", None, False, False, None)
    # Use a dense upstream gradient for the chunked FP32 backward path.
    tied_grad = torch.ones_like(tied_ref)
    tied_ref.backward(tied_grad)
    with patch.object(fast_ops, "FAST_HARD_UNCHUNKED_ELEMENTS", 1):
        with fast_ops.install_fast_ops(cpu_lab, fast_hard_ste=True):
            tied_fast, _ = cpu_lab._EffectiveWeight.apply(tied_source, tied_fast_scale, None, None, module,
                                                          torch.float32, "hard", None, False, False, None)
    tied_fast.backward(tied_grad.clone())
    checks["hard_tied_forward"] = float((tied_ref - tied_fast).detach().abs().max())
    checks["hard_tied_grad_scale"] = float((tied_ref_scale.grad - tied_fast_scale.grad).abs().max())
    if checks["hard_tied_forward"] != 0 or checks["hard_tied_grad_scale"] != 0:
        raise AssertionError(checks)

    def muon_optimizer(params, names):
        group = {"params": params, "lr": 0.01, "weight_decay": 0.001, "betas": (0.9, 0.99)}
        return SimpleNamespace(param_groups=[group], spectral_params=dict(zip(params, names, strict=True)),
                               state=defaultdict(dict), muon_rms_scale=0.7, muon_depth_mult=1.5)

    muon_params = [torch.randn(4, 2, 8, dtype=torch.bfloat16) for _ in range(2)]
    muon_grads = [torch.randn_like(param) for param in muon_params]
    fast_params = [param.clone() for param in muon_params]
    ref_optimizer = muon_optimizer(muon_params, ["model.layers.0.proj", "model.layers.14.proj"])
    fast_optimizer = muon_optimizer(fast_params, ["model.layers.0.proj", "model.layers.14.proj"])
    for ref_param, fast_param, gradient in zip(muon_params, fast_params, muon_grads, strict=True):
        ref_param.grad = gradient
        fast_param.grad = gradient.clone()
        group = ref_optimizer.param_groups[0]
        layer = int(ref_optimizer.spectral_params[ref_param].split(".")[2])
        cpu_lab._muon_ns_step(ref_param, gradient, ref_optimizer.state[ref_param],
                              lr=group["lr"], weight_decay=group["weight_decay"], beta=group["betas"][0],
                              rms_scale=ref_optimizer.muon_rms_scale,
                              depth_multiplier=ref_optimizer.muon_depth_mult if layer >= 14 else 1.0)
    fast_ops.fast_muon_step_all(fast_optimizer, batch_size=16)
    checks["muon_param"] = max(float((a - b).abs().max()) for a, b in zip(muon_params, fast_params, strict=True))
    checks["muon_momentum"] = max(float((ref_optimizer.state[a]["exp_avg"] - fast_optimizer.state[b]["exp_avg"])
                                         .abs().max()) for a, b in zip(muon_params, fast_params, strict=True))
    if not (checks["muon_param"] <= 1e-4 and checks["muon_momentum"] <= 1e-4):
        raise AssertionError(checks)

    gradient = torch.arange(1, 65, dtype=torch.float32).reshape(16, 4)
    names = ["model.layers.0.tall", "model.layers.0.wide"]
    for equal_aspect, expected_ratio in ((False, 2.0), (True, 1.0)):
        # From zero, the resulting parameters are the negated updates.
        tall, wide = torch.zeros(16, 4), torch.zeros(4, 16)
        tall.grad, wide.grad = gradient.clone(), gradient.T.contiguous()
        optimizer = muon_optimizer([tall, wide], names)
        fast_ops.fast_muon_step_all(optimizer, equal_aspect=equal_aspect)
        ratio = (tall.square().mean().sqrt() / wide.square().mean().sqrt()).item()
        key = "muon_equal_aspect_rms_ratio" if equal_aspect else "muon_default_aspect_rms_ratio"
        checks[key] = ratio
        if not math.isclose(ratio, expected_ratio, rel_tol=1e-6):
            raise AssertionError(checks)

    class CheckpointBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])

        def forward(self, hidden):
            for layer in self.layers:
                hidden = torch.tanh(layer(hidden))
            return hidden

    class CheckpointModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = CheckpointBackbone()

        def forward(self, hidden):
            return self.model(hidden)

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
            for layer in self.model.layers:
                original = layer.forward

                def wrapped(*args, _original=original, **kwargs):
                    return torch.utils.checkpoint.checkpoint(
                        lambda *values: _original(*values, **kwargs), *args,
                        use_reentrant=gradient_checkpointing_kwargs["use_reentrant"])

                layer.forward = wrapped

    checkpoint_reference = CheckpointModel().train()
    checkpoint_input = torch.randn(3, 5, 8, requires_grad=True)
    ref_output = checkpoint_reference(checkpoint_input)
    ref_output.square().sum().backward()
    ref_input_grad = checkpoint_input.grad.clone()
    ref_parameter_grads = [param.grad.clone() for param in checkpoint_reference.parameters()]
    for checkpoint_layers in (0, 1, 2):
        candidate = copy.deepcopy(checkpoint_reference).train()
        candidate_input = checkpoint_input.detach().clone().requires_grad_(True)
        for param in candidate.parameters():
            param.grad = None
        fast_ops.enable_selective_checkpointing(candidate, checkpoint_layers)
        output_tensor = candidate(candidate_input)
        output_tensor.square().sum().backward()
        difference = max(float((ref_input_grad - candidate_input.grad).abs().max()),
                         *(float((reference - actual.grad).abs().max())
                           for reference, actual in zip(ref_parameter_grads, candidate.parameters(), strict=True)))
        checks[f"checkpoint_{checkpoint_layers}"] = difference
        if difference != 0:
            raise AssertionError(checks)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trunk.pt"
        target = trunk_checkpoint_target(1000, 0.25, 128)
        calls = []
        def fake_save(destination):
            calls.append(destination)
            destination.write_text("checkpoint")

        assert target == 640
        assert not save_checkpoint_if_due(path, target - 1, target, 0, 0, fake_save)
        assert save_checkpoint_if_due(path, target, target, 0, 0, fake_save)
        assert path.read_text() == "checkpoint" and calls == [path]
        free = shutil.disk_usage(directory).free
        try:
            save_checkpoint_if_due(path, target, target, free, 0, fake_save)
        except OSError:
            checks["trunk_disk_guard"] = 1.0
        else:
            raise AssertionError("trunk checkpoint disk floor did not reject a full disk")
        checks["trunk_trigger"] = 1.0

    if quotient_vocab_phi:
        phi = nn.Parameter(torch.tensor([0.25, 0.75]) + rank)
        vocab = SimpleNamespace(phi=phi)
        student = SimpleNamespace(lm_head=vocab, model=SimpleNamespace(embed_tokens=vocab))
        project_quotient_vocab_phi(student, size)
        # The local means differ, so rank one must use rank zero's mean.
        difference = (phi.detach() - torch.tensor([-0.25, 0.25]).add_(rank)).abs().max()
        if size > 1:
            dist.all_reduce(difference, op=dist.ReduceOp.MAX)
        checks["quotient_vocab_phi_max_diff"] = difference.item()
        if difference.item() != 0.0:
            raise AssertionError(checks)
    if size == 2:
        ddp_receipt = _v2_ddp_parity_test(output, rank, size)
        checks["ddp_param_diff"] = max(ddp_receipt["rank_differences"])
        checks["ddp_param_diff_by_step"] = ddp_receipt["rank_differences"]
        checks["ddp_pre_sync_grad_diff_by_step"] = ddp_receipt["pre_sync_gradient_differences"]
        checks["ddp_single_rank_reference_diff"] = max(ddp_receipt["single_rank_reference_differences"])
        checks["ddp_muon_reference_momentum_diff"] = ddp_receipt["muon_reference_momentum_difference"]
        checks["ddp_muon_state_roundtrip_diff"] = ddp_receipt["muon_state_roundtrip_difference"]
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"backend": "gloo", "ranks": size, "checks": checks}, indent=2) + "\n")
        print(json.dumps(checks), flush=True)


def _v2_ddp_parity_test(output, rank, size):
    import copy
    from types import SimpleNamespace
    from torch import nn
    from src import binary17b_lab as cpu_lab

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.embed_tokens = nn.Embedding(128, 128, dtype=torch.bfloat16)
            self.layers = nn.ModuleList(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16) for _ in range(2))
            self.norm = nn.RMSNorm(128, eps=1e-6, dtype=torch.bfloat16)
            self.norm.variance_epsilon = 1e-6

        def forward(self, input_ids, *, use_cache, output_hidden_states=False):
            hidden = self.embed_tokens(input_ids)
            states = [hidden]
            for layer in self.layers:
                hidden = hidden + torch.tanh(layer(hidden))
                states.append(hidden)
            return SimpleNamespace(last_hidden_state=self.norm(hidden), hidden_states=states)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.config = self.model.config
            self.lm_head = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight

    class Stream:
        def batches(self, offset, count, length, per_batch, device):
            return list(torch.arange(offset, offset + count, device=device).reshape(-1, length).split(per_batch))

    def make_student(teacher_model):
        student_model = Model()
        for index, layer in enumerate(teacher_model.model.layers):
            student_model.model.layers[index] = cpu_lab.Q10Linear(layer.weight, "hard_ste", lat_clip=4.0)
        student_model.model.norm = cpu_lab.MultiplicativeRMSNorm(teacher_model.model.norm)
        student_model.model.embed_tokens = student_model.lm_head = cpu_lab.Q10TiedVocab(
            teacher_model.model.embed_tokens, "ctrl_zeroflip")
        return student_model

    torch.manual_seed(1234)
    teacher = Model().eval().requires_grad_(False)
    student = make_student(teacher)
    reference_student = copy.deepcopy(student)
    optimizer = cpu_lab.make_optimizer(student, lr=0.015, scale_lr=0.0045, norm_lr=0.0022,
                                       lat_opt="muon_ns", muon_rms_scale=0.025)
    reference_optimizer = cpu_lab.make_optimizer(reference_student, lr=0.015, scale_lr=0.0045,
                                                 norm_lr=0.0022, lat_opt="muon_ns", muon_rms_scale=0.025)
    install_gradient_sync(optimizer, size)
    optimizer._wave5_coalesced_sync = True
    optimizer._wave5_sync_fn = fast_ops.synchronize_gradients_coalesced
    ids = torch.randint(0, 128, (512,), generator=torch.Generator().manual_seed(1234))
    rank_differences, reference_differences = [], []
    pre_sync_gradient_differences = []
    synchronize_coalesced = fast_ops.synchronize_gradients_coalesced

    def check_and_sync(active, world_size):
        gradients = torch.cat([param.grad.detach().flatten().float()
                               for param in active.spectral_params if param.grad is not None])
        rank_zero_gradients = gradients.clone()
        dist.broadcast(rank_zero_gradients, src=0)
        difference = (gradients - rank_zero_gradients).abs().max()
        dist.all_reduce(difference, op=dist.ReduceOp.MAX)
        pre_sync_gradient_differences.append(difference.item())
        synchronize_coalesced(active, world_size)

    for step in range(4):
        offset = step * 128
        settings = SimpleNamespace(seq_lens=(16, 32))
        batch_settings = SimpleNamespace(micro_batch_tokens=32)
        reference_batches = make_batches(Stream(), settings, batch_settings, offset, 128, step, 0, 1,
                                         torch.device("cpu"))
        local_batches = make_batches(Stream(), settings, batch_settings, offset, 128, step, rank, size,
                                     torch.device("cpu"))
        cpu_lab.train_step(reference_student, teacher, [ids[rows] for rows in reference_batches],
                           reference_optimizer, vocab_size=128, chunk_positions=32,
                           gird_layers=(0, 1), gird_subsample=8, gird_gram_weight=5.0,
                           gird_cka_weight=1.0, renorm_rho=1.08)
        with (patch.object(fast_ops, "synchronize_gradients_coalesced", check_and_sync),
              fast_ops.FastMuonPatch(optimizer, rank=rank, world_size=size, shard_muon=True, batch_size=16),
              fast_ops.install_fast_ops(cpu_lab, fused_kl=True, fast_hard_ste=True)):
            cpu_lab.train_step(student, teacher, [ids[rows] for rows in local_batches], optimizer,
                               vocab_size=128, chunk_positions=32, gird_layers=(0, 1),
                               gird_subsample=8, gird_gram_weight=5.0, gird_cka_weight=1.0,
                               renorm_rho=1.08)
        if len(pre_sync_gradient_differences) != step + 1:
            raise AssertionError(f"Expected one gradient sync at step {step + 1}: {pre_sync_gradient_differences}")
        gradient_difference = pre_sync_gradient_differences[-1]
        if not math.isfinite(gradient_difference) or gradient_difference <= 0.0:
            raise AssertionError(f"Expected distinct rank-local Muon gradients at step {step + 1}: {gradient_difference}")
        rank_differences.append(max_rank_difference(student))
        local_reference_diff = max((left.detach().float() - right.detach().float()).abs().max()
                                   for left, right in zip(student.parameters(), reference_student.parameters(),
                                                          strict=True))
        dist.all_reduce(local_reference_diff, op=dist.ReduceOp.MAX)
        reference_differences.append(float(local_reference_diff))
    fast_ops.gather_sharded_muon_state(optimizer, rank, size, fp32_state=False)
    saved_states = {}
    momentum_difference = torch.zeros((), dtype=torch.float32)
    for param, reference_param in zip(optimizer.spectral_params, reference_optimizer.spectral_params,
                                      strict=True):
        state = optimizer.state[param]
        reference_state = reference_optimizer.state[reference_param]
        saved_states[param] = (state["exp_avg"].clone(), state["step"])
        momentum_difference = torch.maximum(
            momentum_difference, (state["exp_avg"].float() - reference_state["exp_avg"].float()).abs().max())
        if state["step"] != reference_state["step"]:
            momentum_difference.fill_(math.inf)
    dist.all_reduce(momentum_difference, op=dist.ReduceOp.MAX)
    fast_ops.restore_sharded_muon_state(optimizer, rank, size)
    fast_ops.gather_sharded_muon_state(optimizer, rank, size, fp32_state=False)
    roundtrip_difference = torch.zeros((), dtype=torch.float32)
    for param, (saved_momentum, saved_step) in saved_states.items():
        state = optimizer.state[param]
        roundtrip_difference = torch.maximum(
            roundtrip_difference, (state["exp_avg"].float() - saved_momentum.float()).abs().max())
        if state["step"] != saved_step:
            roundtrip_difference.fill_(math.inf)
    dist.all_reduce(roundtrip_difference, op=dist.ReduceOp.MAX)
    if (any(value != 0.0 for value in rank_differences)
            or not all(value <= 1e-4 for value in reference_differences)
            or not momentum_difference.item() <= 1e-4
            or roundtrip_difference.item() != 0.0):
        raise AssertionError(dict(rank=rank, rank_differences=rank_differences,
                                  reference_differences=reference_differences,
                                  momentum_difference=momentum_difference.item(),
                                  roundtrip_difference=roundtrip_difference.item()))
    return {"rank_differences": rank_differences,
            "pre_sync_gradient_differences": pre_sync_gradient_differences,
            "single_rank_reference_differences": reference_differences,
            "muon_reference_momentum_difference": momentum_difference.item(),
            "muon_state_roundtrip_difference": roundtrip_difference.item()}


def configure_compile(targets, student, teacher):
    # Keep module names and state_dict layout intact when compiling forwards.
    if "teacher" in targets:
        teacher.model.forward = torch.compile(teacher.model.forward, dynamic=False)
    if "student" in targets:
        student.model.forward = torch.compile(student.model.forward, dynamic=False)
    if "kl" in targets:
        lab._ProjectedKL.forward = staticmethod(torch.compile(lab._ProjectedKL.forward, dynamic=False))
        lab._ProjectedKL.backward = staticmethod(torch.compile(lab._ProjectedKL.backward, dynamic=False))
    if "muon" in targets:
        lab._muon_polar = torch.compile(lab._muon_polar, dynamic=False)
    if "gird" in targets:
        gird.gram_mse_nonsink = torch.compile(gird.gram_mse_nonsink, dynamic=False)
        gird.linear_cka_nonsink = torch.compile(gird.linear_cka_nonsink, dynamic=False)


def run_baseline_profile(args, extra, device):
    original_step = baseline.train_step
    profile = None
    calls = 0

    class ProfileComplete(Exception):
        pass

    def train_step(*positionals, **keywords):
        nonlocal profile, calls
        calls += 1
        if calls <= extra.profile_warmup:
            return original_step(*positionals, **keywords)
        if profile is None:
            profile = Profile(device)
        start = time.monotonic()
        with profile.record():
            result = original_step(*positionals, **keywords)
        torch.cuda.synchronize(device)
        profile.finish_step(time.monotonic() - start, sum(ids.numel() for ids in positionals[2]))
        if len(profile.steps) == extra.profile_steps:
            data = profile.summary()
            baseline.write_report(args.output.with_suffix(".profile.json"), data)
            print(json.dumps(data), flush=True)
            raise ProfileComplete
        return result

    teacher = baseline.Qwen3ForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, local_files_only=True)
    teacher.eval().requires_grad_(False)
    teacher.config.use_cache = False
    windows = baseline.read_eval_windows(args.eval_splits, seq_len=args.eval_seq_len,
                                         per_domain=args.eval_seqs_per_domain, vocab_size=args.eval_vocab_size)
    start = time.monotonic()
    with patch.object(baseline, "train_step", train_step):
        try:
            baseline.run_training(args, teacher, windows, device, {}, start)
        except ProfileComplete:
            return
    raise RuntimeError("The baseline token budget ended before profiling was complete")


def verify_space(path, floor, reserve=0):
    free = shutil.disk_usage(path).free
    if free <= floor + reserve:
        raise OSError(f"Disk guard requires {floor + reserve:,} bytes free, found {free:,}")


def can_write_checkpoint(path, floor, reserve, device, rank, size):
    ok, free = False, -1
    if rank == 0:
        try:
            free = shutil.disk_usage(path.parent).free
        except OSError:
            # Broadcast the failure too, so peers never enter the save alone.
            pass
        ok = free > floor + reserve
    if size > 1:
        decision = torch.tensor([int(ok), free], dtype=torch.int64, device=device)
        dist.broadcast(decision, src=0)
        ok, free = decision.tolist()
    return bool(ok), free


def trunk_checkpoint_target(total_tokens, wsd_decay_frac, step_tokens):
    cooldown_start = total_tokens * (1 - wsd_decay_frac)
    step_tokens = max(1, step_tokens)
    return math.floor(cooldown_start / step_tokens) * step_tokens


def save_checkpoint_if_due(path, tokens, target, disk_floor_bytes, reserve, save):
    if tokens < target:
        return False
    verify_space(path.parent, disk_floor_bytes, reserve)
    save(path)
    return True


def restore_tikhonov_state(optimizer, checkpoint, *, fp32_state):
    """Restore the scalar tracker and preserve saved FP32 EMA precision on owners."""
    for group, saved_group in zip(optimizer.param_groups, checkpoint["param_groups"], strict=True):
        for param, key in zip(group["params"], saved_group["params"], strict=True):
            if param not in optimizer.spectral_params:
                continue
            state = optimizer.state.get(param, {})
            if "exp_avg" not in state:
                continue
            saved = checkpoint["state"][key]
            # The latent-state loader reconstructs only step and BF16 exp_avg.
            if "v_ema" in saved:
                state["v_ema"] = float(saved["v_ema"])
            if fp32_state and saved["exp_avg"].dtype == torch.float32:
                state["exp_avg"] = saved["exp_avg"].to(param.device)


def add_vocab_optimizer_group(optimizer, vocab_param, extra):
    assert vocab_param not in optimizer.spectral_params
    for index, group in enumerate(optimizer.param_groups):
        params = [param for param in group["params"] if param is not vocab_param]
        if len(params) != len(group["params"]):
            if params:
                group["params"] = params
            else:
                del optimizer.param_groups[index]
            break
    else:
        raise ValueError("Vocabulary latents are missing from the optimizer")
    lr = 1.0 if extra.vocab_lat_target_p99_rms > 0.0 else extra.vocab_lat_lr
    optimizer.add_param_group(dict(
        params=[vocab_param], lr=lr, initial_lr=lr, weight_decay=extra.vocab_lat_wd, vocab_sgd=True,
        vocab_beta1=extra.vocab_lat_beta1, vocab_target_p99_rms=extra.vocab_lat_target_p99_rms,
        vocab_max_row_rms=extra.vocab_lat_max_row_rms, vocab_fp32_state=extra.vocab_lat_fp32_state,
    ))


def load_vocab_optimizer_state(optimizer, checkpoint):
    """Keep vocab momentum out of the baseline loader's 3D BF16 cast."""
    saved_group = checkpoint["param_groups"][-1]
    if not saved_group.get("vocab_sgd", False):
        raise ValueError("Checkpoint has no vocab SGD group. Use --fresh-resume to initialize it.")
    (vocab_key,) = saved_group["params"]
    (vocab_param,) = optimizer.param_groups[-1]["params"]
    states = checkpoint["state"].copy()
    vocab_state = states.pop(vocab_key, None)
    optimizer.load_state_dict({**checkpoint, "state": states})
    if vocab_state:
        dtype = torch.float32 if saved_group["vocab_fp32_state"] else torch.bfloat16
        optimizer.state[vocab_param] = dict(
            step=int(vocab_state["step"]), exp_avg=vocab_state["exp_avg"].to(device=vocab_param.device, dtype=dtype),
        )


def verify_q10_payload(student):
    payload = lab.q10_byte_census(student)
    if payload["total_bytes"] != baseline.BONSAI_PAYLOAD_BYTES:
        raise ValueError(f"Q1_0 payload changed: {payload}")
    return payload


def resolve_unrotated_vocab_resume(extra, args, ancestry):
    """Resolve whether this resume should preserve or create an unrotated vocabulary."""
    saved_unrotated = bool(ancestry.get("unrotated_vocab", False))
    if saved_unrotated and not extra.unrotate_vocab:
        raise ValueError("Resuming an unrotated vocabulary checkpoint requires --unrotate-vocab")
    want_unrotated = bool(extra.unrotate_vocab or saved_unrotated)
    convert_unrotated = bool(extra.unrotate_vocab and not saved_unrotated)
    if convert_unrotated and not args.fresh_resume:
        raise ValueError("Converting a rotated checkpoint to unrotated tied vocab requires --fresh-resume")
    return want_unrotated, convert_unrotated


def set_body_ste_scale_power(student, *, lab, power: float, scope: str) -> None:
    """Apply the optional scale-decoupled STE power to selected body projections."""
    if power == 1.0:
        return
    if scope == "mlp":
        selected_suffixes = (".gate_proj", ".up_proj", ".down_proj")
    elif scope == "attn":
        selected_suffixes = (".q_proj", ".k_proj", ".v_proj", ".o_proj")
    elif scope == "all":
        selected_suffixes = None
    else:
        raise ValueError(f"Unknown STE scale-power scope {scope!r}")
    for path in lab.body_paths(student):
        if selected_suffixes is None or path.endswith(selected_suffixes):
            module = student.get_submodule(path)
            if not isinstance(module, lab.Q10TiedVocab):
                module._ste_scale_power = float(power)


def train(args, extra, device, rank, size):
    start = time.monotonic()
    stop = False

    def stop_after_step(signum, frame):
        nonlocal stop
        stop = True

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop_after_step)

    read = torch.load(args.resume_from, map_location="cpu", weights_only=True, mmap=True)
    resume_size = (args.resume_from.stat().st_size
                   if args.resume_from is not None and args.resume_from.exists() else 10_000_000_000)
    # Reserve at least 10 GB for the transient atomic write.
    reserve = max(10_000_000_000, resume_size) + (3_000_000_000 if extra.muon_fp32_state else 0)
    disk_floor = extra.disk_floor_bytes

    def checkpoint_space_error(path, *, required=False):
        ok, free = can_write_checkpoint(path, disk_floor, reserve, device, rank, size)
        if not ok:
            available = f"found {free:,}" if free >= 0 else "free space unavailable"
            error = f"Disk guard requires more than {disk_floor + reserve:,} bytes free, {available}"
            if required:
                raise OSError(f"{path}: {error}")
            return error
        return None

    if extra.profile_steps == 0:
        checkpoint_space_error(args.save_checkpoint, required=True)
    state = {} if args.fresh_resume else {key: read.get(key) for key in
                                        ("tokens", "steps", "rungs", "optimizer_state", "train_seconds")}
    parent_tokens = read["tokens"]
    del read
    freeze_vocab_signs = bool(getattr(args, "freeze_vocab_signs", True))
    student, ancestry = baseline.restore_checkpoint_student(
        args.resume_from, args.teacher, freeze_vocab_signs=True if freeze_vocab_signs else None,
    )
    want_unrotated_vocab, convert_unrotated_vocab = resolve_unrotated_vocab_resume(extra, args, ancestry)
    if (ancestry["mode"] != args.mode or not ancestry["quarot"] or not ancestry["quantize_vocab"]
            or ancestry["checkpoint_vocab_size"] != args.train_vocab_size):
        raise ValueError(f"Checkpoint is incompatible with the Wave 5 training configuration: {ancestry}")
    convert_vocab = not freeze_vocab_signs and ancestry["freeze_vocab_signs"]
    if convert_vocab and not args.fresh_resume:
        raise ValueError("Unfreezing a frozen vocabulary checkpoint requires --fresh-resume")
    for module in lab.quantized_modules(student):
        module.lat_clip = args.lat_clip
    exact_payload = verify_q10_payload(student)
    if not convert_vocab and not convert_unrotated_vocab:
        student = student.to(device).train()
    teacher = baseline.Qwen3ForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, local_files_only=True)
    if convert_unrotated_vocab:
        from src.quarot_q10 import convert_tied_vocab_to_unrotated_teacher

        convert_tied_vocab_to_unrotated_teacher(
            student, teacher, lab=lab, init_scale_mult=extra.unrotate_vocab_init_scale_mult,
            lat_clip=args.lat_clip,
        )
        exact_payload = verify_q10_payload(student)
    if convert_vocab:
        fast_ops.unfreeze_tied_vocab_from_teacher(
            student, teacher, lab=lab, quarot=not want_unrotated_vocab, lat_clip=args.lat_clip,
        )
        exact_payload = verify_q10_payload(student)
    if convert_vocab or convert_unrotated_vocab:
        student = student.to(device).train()
    set_body_ste_scale_power(student, lab=lab, power=extra.ste_scale_power,
                             scope=extra.ste_scale_power_scope)
    teacher = teacher.to(device).eval().requires_grad_(False)
    teacher.config.use_cache = False
    ckpt_layers = extra.ckpt_layers
    if ckpt_layers < 0:
        ckpt_layers = len(student.model.layers) if args.gradient_checkpointing else 0
    fast_ops.enable_selective_checkpointing(student, ckpt_layers)
    if extra.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if device.type == "cuda":
        print(f"rank {rank}: model dtypes student={student.model.embed_tokens.compute_dtype} "
              f"teacher={teacher.lm_head.weight.dtype}", flush=True)
    optimizer = lab.make_optimizer(student, lr=args.lr, scale_lr=args.scale_lr, norm_lr=args.norm_lr,
                                   scale_wd=args.scale_wd, lat_wd=args.lat_wd, beta2=args.beta2,
                                   lat_opt=args.lat_opt, muon_rms_scale=args.muon_rms_scale,
                                   muon_depth_mult=args.muon_depth_mult)
    if not freeze_vocab_signs:
        add_vocab_optimizer_group(optimizer, student.lm_head.w_lat, extra)
    optimizer.num_layers = int(student.config.num_hidden_layers)
    if extra.muon_tail_layers > optimizer.num_layers:
        raise ValueError("--muon-tail-layers cannot exceed the number of transformer layers")
    opt_state = state.pop("optimizer_state", None)
    if opt_state is not None:
        if freeze_vocab_signs:
            optimizer.load_state_dict(opt_state)
        else:
            load_vocab_optimizer_state(optimizer, opt_state)
        if extra.shard_muon:
            fast_ops.restore_sharded_muon_state(optimizer, rank, size)
        if extra.muon_tikhonov_c > 0.0:
            restore_tikhonov_state(optimizer, opt_state, fp32_state=extra.muon_fp32_state)
        if extra.muon_fp32_state:
            fast_ops.cast_muon_state_fp32(optimizer)
    del opt_state
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    install_gradient_sync(optimizer, size)
    optimizer._wave5_coalesced_sync = extra.coalesced_sync
    optimizer._wave5_sync_fn = (fast_ops.synchronize_gradients_coalesced if extra.coalesced_sync
                                else synchronize_gradients)
    tokens = state.get("tokens") or 0
    steps = state.get("steps") or 0
    if tokens > args.total_tokens:
        raise ValueError("Checkpoint offset exceeds this stream's token budget. Use --fresh-resume for a new stream.")
    if extra.train_offset_tokens and extra.train_offset_tokens % math.lcm(*args.seq_lens):
        raise ValueError("--train-offset-tokens must align to the least common multiple of sequence lengths")
    if any(rung % (size * math.lcm(*args.seq_lens)) for rung in args.eval_rungs):
        raise ValueError("Evaluation rungs must align to full sequences on all ranks")
    initial_tokens, initial_steps = tokens, steps
    prior_seconds = state.get("train_seconds") or 0
    train_seconds = 0.0
    servo_scale = 1.0
    init_resume = args.fresh_resume
    compiled = False
    eager_student, eager_teacher = student.model.forward, teacher.model.forward
    opt_in_defaults = dict(hysteretic_sign_gate=False, commit_margin=0.0,
                           circuit_aspect_muon=False, servo_target_p05=0.0,
                           fp16_scale_ste=False, quotient_vocab_phi=False, ns_steps=5,
                           unrotate_vocab=False, unrotate_vocab_init_scale_mult=1.0,
                           ste_scale_power=1.0, ste_scale_power_scope="all",
                           body_scale_max=0.0, body_scale_min=0.0,
                           muon_momentum_mode="legacy_add", muon_beta1=None,
                           muon_bias_correct=False, muon_fp32_state=False, train_offset_tokens=0,
                           allow_unfrozen_vocab_signs=False, vocab_lat_lr=0.0, vocab_lat_beta1=0.80,
                           vocab_lat_target_p99_rms=0.0005, vocab_lat_max_row_rms=0.005,
                           vocab_lat_fp32_state=False, vocab_lat_wd=0.0,
                           soft_fwd_t_min=0.0, soft_fwd_t_max=32.0,
                           soft_fwd_melt_frac=0.40, soft_fwd_ramp_frac=0.35)
    report = dict(config={name: str(value) if isinstance(value, Path) else value
                          for name, value in vars(args).items()},
                  acceleration={name: str(value) if isinstance(value, Path) else value
                                for name, value in vars(extra).items()
                                if (name not in opt_in_defaults or value != opt_in_defaults[name])
                                and (extra.soft_fwd_t_min > 0.0 or not name.startswith("soft_fwd_"))},
                  parent_checkpoint_tokens=parent_tokens, resume_tokens=tokens, world_size=size,
                  freeze_vocab_signs=freeze_vocab_signs, byte_census=exact_payload,
                  unrotated_vocab=want_unrotated_vocab,
                  rungs=state.get("rungs") or [])
    report["acceleration"].update(
        muon_tail_layers=int(extra.muon_tail_layers), muon_tail_mult=float(extra.muon_tail_mult),
        muon_tikhonov_c=float(extra.muon_tikhonov_c), muon_tikhonov_warmup=int(extra.muon_tikhonov_warmup),
        num_layers=optimizer.num_layers, unrotate_vocab=bool(extra.unrotate_vocab),
        unrotate_vocab_init_scale_mult=float(extra.unrotate_vocab_init_scale_mult),
        ste_scale_power=float(extra.ste_scale_power), ste_scale_power_scope=extra.ste_scale_power_scope,
        body_scale_max=float(extra.body_scale_max), body_scale_min=float(extra.body_scale_min),
        unrotated_vocab=want_unrotated_vocab)
    mobility_tracker = None
    if rank == 0:
        if extra.log_mobility:
            tracker_kwargs = {"rotate_vocab": False} if want_unrotated_vocab else {}
            mobility_tracker = fast_ops.QuaRotMobilityTracker(
                args.teacher, lab, apply_quarot=bool(ancestry.get("quarot")),
                **tracker_kwargs,
            )
        windows = baseline.read_eval_windows(args.eval_splits, seq_len=args.eval_seq_len,
                                             per_domain=args.eval_seqs_per_domain, vocab_size=args.eval_vocab_size)
        teacher_cache = lab.cache_eval_teacher(teacher, windows, device, args.eval_batch_size)
    stream = baseline.TokenStream(args.train_tokens, vocab_size=args.train_vocab_size,
                                  total_tokens=extra.train_offset_tokens + args.total_tokens)
    last_kl = None
    checkpoint_at = None
    status = "running"
    profile = None
    trunk_attempted = False
    trunk_token_target = trunk_checkpoint_target(args.total_tokens, args.wsd_decay_frac, args.step_tokens)
    cooldown_token_start = args.total_tokens * (1 - args.wsd_decay_frac)

    def save_checkpoint(path, *, required=False):
        error = checkpoint_space_error(path, required=required)
        if error:
            if rank == 0:
                warning = f"skipping checkpoint save {path} at {tokens:,} tokens ({error})"
                report["last_checkpoint_warning"] = warning
                print(f"[disk-guard] WARNING: {warning}", flush=True)
            return False
        if extra.shard_muon:
            fast_ops.gather_sharded_muon_state(optimizer, rank, size,
                                               fp32_state=extra.muon_fp32_state)
        if rank == 0:
            baseline.save_checkpoint(path, student, tokens=tokens, steps=steps,
                                     optimizer=optimizer, rungs=report["rungs"], last_kl=last_kl,
                                     train_seconds=prior_seconds + train_seconds)
        if extra.shard_muon:
            fast_ops.restore_sharded_muon_state(optimizer, rank, size)
        return True

    def save_trunk_checkpoint_if_due(force=False):
        nonlocal trunk_attempted
        if not extra.save_trunk_checkpoint or trunk_attempted or tokens > cooldown_token_start:
            return
        if force or tokens >= trunk_token_target:
            trunk_attempted = True
            save_checkpoint(extra.save_trunk_checkpoint)

    def checkpoint(required=False):
        nonlocal checkpoint_at
        if save_checkpoint(args.save_checkpoint, required=required):
            checkpoint_at = tokens

    rungs = args.eval_rungs
    while True:
        evaluate_rung = tokens in rungs and (init_resume or tokens > initial_tokens or not report["rungs"]
                                            or report["rungs"][-1]["tokens"] != tokens)
        if rank == 0 and evaluate_rung:
            torch.cuda.empty_cache()
            # Evaluations use the original eager forward even after the
            # training forward was compiled.
            with patch.object(student.model, "forward", eager_student), patch.object(
                    teacher.model, "forward", eager_teacher):
                hard = lab.evaluate(student, teacher, windows, teacher_cache, device=device,
                                    vocab_size=args.eval_vocab_size, batch_size=args.eval_batch_size,
                                    chunk_positions=args.kl_chunk_positions, hard=True)
                if mobility_tracker is not None:
                    hard.update(mobility_tracker.measure(student, lab))
            if hasattr(optimizer, "_vocab_last"):
                hard["vocab_opt"] = optimizer._vocab_last
            if tokens == 0 and extra.expected_initial_hard_kl is not None:
                if hard["sink_kl"] != extra.expected_initial_hard_kl:
                    raise ValueError(f"Unexpected initial hard KL: {hard['sink_kl']:.9f}")
            rung = dict(tokens=tokens, steps=steps, sink_kl_hard=hard["sink_kl"], eval=dict(hard=hard),
                        elapsed_sec=time.monotonic() - start, train_seconds=prior_seconds + train_seconds,
                        tok_per_gpu_hr=3600 * (tokens - initial_tokens) / (train_seconds * size)
                        if train_seconds else None)
            report["rungs"].append(rung)
            baseline.write_report(args.output, dict(report, status="running", tokens=tokens, steps=steps))
            mobility_log = "".join(
                f" | {key} {hard[key]:.6f}" for key in ("body_flip_frac", "d5", "d9")
                if hard.get(key) is not None
            )
            if hard.get("head_flip_frac"):
                mobility_log += f" | head_flip {hard['head_flip_frac']:.6f}"
            print(f"rung {tokens:,} | hard KL {hard['sink_kl']:.9f} | "
                  f"C4 PPL {hard['c4_ppl']:.6f} | WT2 PPL {hard['wt2_ppl']:.6f}{mobility_log}", flush=True)
        save_trunk_checkpoint_if_due()
        if evaluate_rung:
            save_on_rung = args.checkpoint_on_rung and tokens > initial_tokens and not extra.profile_steps
            if save_on_rung:
                checkpoint(required=False)
            if size > 1:
                dist.barrier()
        if extra.profile_steps and profile is not None and len(profile.steps) >= extra.profile_steps:
            status = "profile_complete"
            break
        if tokens == args.total_tokens:
            status = "complete"
            break
        deadline = args.soft_deadline_sec and time.monotonic() - start >= args.soft_deadline_sec
        if size > 1:
            flags = torch.tensor([int(stop), int(bool(deadline))], device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            stop, deadline = flags.tolist()
        if stop or deadline:
            status = "signal" if stop else "soft_deadline"
            break
        if not compiled and extra.compile_target:
            configure_compile(extra.compile_target, student, teacher)
            compiled = True
        step_start = time.monotonic()
        next_rung = next(rung for rung in rungs if rung > tokens)
        count = min(args.step_tokens, next_rung - tokens)
        if tokens < cooldown_token_start < tokens + count:
            save_trunk_checkpoint_if_due(force=True)
        batches = make_batches(stream, args, extra, tokens, count, steps, rank, size, device)
        baseline.configure_lr(optimizer, args, tokens)
        if extra.servo_target_p05 > 0.0 and (steps == initial_steps or steps % 10 == 0):
            servo_scale = fast_ops.compute_muon_servo_scale(
                optimizer, extra.servo_target_p05, rank=rank, world_size=size, device=device,
            )
        gird_on = steps % extra.gird_every == 0
        gram = baseline.gird_weight_schedule(args.gird_gram_weight, args, tokens) if gird_on else 0.0
        cka = baseline.gird_weight_schedule(args.gird_cka_weight, args, tokens) if gird_on else 0.0
        soft_fwd_t = compute_soft_fwd_t(
            tokens / args.total_tokens if args.total_tokens else 1.0,
            extra.soft_fwd_t_min, extra.soft_fwd_t_max,
            extra.soft_fwd_melt_frac, extra.soft_fwd_ramp_frac,
        )
        profiling = extra.profile_steps and steps - initial_steps >= extra.profile_warmup
        if profiling and profile is None:
            profile = Profile(device)
        with ExitStack() as stack:
            if profiling:
                stack.enter_context(profile.record())
            stack.enter_context(torch.autocast(device.type, dtype=torch.bfloat16, enabled=extra.bf16_autocast))
            muon_patch = (fast_ops.FastMuonPatch(optimizer, rank=rank, world_size=size,
                                                shard_muon=extra.shard_muon,
                                                batch_size=extra.muon_batch_size,
                                                equal_aspect=extra.equal_aspect_muon,
                                                servo_scale=servo_scale,
                                                hysteretic_sign_gate=extra.hysteretic_sign_gate,
                                                commit_margin=extra.commit_margin,
                                                circuit_aspect=extra.circuit_aspect_muon,
                                                ns_steps=extra.ns_steps,
                                                momentum_mode=extra.muon_momentum_mode,
                                                beta1=extra.muon_beta1,
                                                bias_correct=extra.muon_bias_correct,
                                                fp32_state=extra.muon_fp32_state,
                                                tail_layers=extra.muon_tail_layers,
                                                tail_mult=extra.muon_tail_mult,
                                                tikhonov_c=extra.muon_tikhonov_c,
                                                tikhonov_warmup=extra.muon_tikhonov_warmup)
                          if extra.fast_muon else ExitStack())
            stack.enter_context(muon_patch)
            with fast_ops.install_fast_ops(lab, fused_kl=extra.fused_kl and args.reverse_kl_weight == 0.0,
                                           fast_hard_ste=extra.fast_hard_ste,
                                           fp16_scale_ste=extra.fp16_scale_ste,
                                           soft_fwd_t=soft_fwd_t):
                last_kl, _ = lab.train_step(student, teacher, batches, optimizer, vocab_size=args.train_vocab_size,
                                           chunk_positions=args.kl_chunk_positions, norm_wd=args.norm_wd,
                                           renorm_rho=args.renorm_rho, gird_gram_weight=gram, gird_cka_weight=cka,
                                           gird_layers=args.gird_layers, gird_subsample=args.gird_subsample,
                                           teacher_temperature=args.teacher_temperature, reverse_kl_weight=args.reverse_kl_weight)
        if extra.quotient_vocab_phi:
            project_quotient_vocab_phi(student, size)
        if extra.body_scale_min > 0.0 or extra.body_scale_max > 0.0:
            fast_ops.clamp_body_scales_(student, lab, scale_min=extra.body_scale_min,
                                        scale_max=extra.body_scale_max)
            report["body_scale_guard"] = dict(
                scale_min=extra.body_scale_min, scale_max=extra.body_scale_max,
                **fast_ops.clamp_body_scales_.last_stats,
            )
        if size > 1:
            dist.all_reduce(last_kl)
            last_kl.div_(size)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        last_kl = float(last_kl)
        if not math.isfinite(last_kl):
            raise FloatingPointError(f"Non-finite training KL at {tokens:,} tokens")
        elapsed = time.monotonic() - step_start
        if profiling:
            profile.finish_step(elapsed, count // size)
        train_seconds += elapsed
        tokens += count
        steps += 1
        if rank == 0 and ((steps - initial_steps) in (1, 2, 4) or steps % 10 == 0):
            servo_log = f" | servo_scale {servo_scale:.6f}" if extra.servo_target_p05 > 0.0 else ""
            soft_log = f" | soft_t {soft_fwd_t:.3f}" if extra.soft_fwd_t_min > 0.0 else ""
            print(f"step {steps} | tokens {tokens:,} | sink KL {last_kl:.6f} | "
                  f"train sec {train_seconds:.6f} | "
                  f"tok/GPU-hr {3600 * (tokens - initial_tokens) / (train_seconds * size):.0f} | "
                  f"peak alloc B {torch.cuda.max_memory_allocated(device)} | "
                  f"peak reserved B {torch.cuda.max_memory_reserved(device)}{servo_log}{soft_log}", flush=True)

    rank_difference = max_rank_difference(student) if extra.verify_rank_diff and size > 1 else None
    if rank_difference is not None and rank_difference != 0.0:
        raise AssertionError(f"DDP parameter difference is {rank_difference}")
    if args.save_checkpoint and checkpoint_at != tokens and not extra.profile_steps:
        checkpoint(required=False)
    if rank == 0:
        report.update(status=status, steps=steps, tokens=tokens, train_seconds=prior_seconds + train_seconds,
                      train_sink_kl=last_kl, elapsed_sec=time.monotonic() - start)
        if rank_difference is not None:
            report["max_abs_param_diff"] = rank_difference
        if profile and profile.steps:
            report["profile"] = profile.summary()
            report["profile"]["warmup_train_seconds"] = train_seconds - report["profile"]["elapsed_train_sec"]
            print(json.dumps(report["profile"]), flush=True)
        baseline.write_report(args.output, report)
    if size > 1:
        dist.barrier()


def main(argv=None):
    global baseline
    if not any(flag in (sys.argv[1:] if argv is None else argv)
               for flag in ("--ddp-parity-test", "--v2-cpu-test")):
        import run_wave23_gird as baseline
    extra, args = parse_args(argv)
    rank, size = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (1, 2):
        raise ValueError("Wave 5 supports one or two ranks")
    if size > 1:
        dist.init_process_group("gloo" if (extra.ddp_parity_test or extra.v2_cpu_test)
                                else "nccl", timeout=timedelta(minutes=20))
    try:
        torch.set_num_threads(1)
        if extra.ddp_parity_test:
            parity_test(extra.ddp_parity_test, rank, size)
            return
        if extra.v2_cpu_test:
            v2_cpu_test(extra.v2_cpu_test, rank, size, quotient_vocab_phi=extra.quotient_vocab_phi)
            return
        torch.manual_seed(args.seed)
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if extra.baseline_profile:
            if size != 1:
                raise ValueError("The baseline profile requires one rank")
            run_baseline_profile(args, extra, device)
        else:
            train(args, extra, device, rank, size)
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
