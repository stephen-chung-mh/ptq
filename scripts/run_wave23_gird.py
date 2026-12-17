#!/usr/bin/env python3
"""Train Qwen3-1.7B Q1_0 arms or benchmark the published Bonsai GGUF."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.binary17b_lab import (
    DEFAULT_RHO_NORM_MIN, HARD_MARGIN_CAP_MODES, LAT_OPTIMIZERS, LBA_MODES, MODES, PROG_NORMALIZERS,
    SPECTRAL_LAT_OPTIMIZERS,
    amputate_latent_barriers, apply_quarot_r1, attach_teacher_backward_reference, body_paths, bonsai_forensics,
    cache_eval_teacher, checkpoint_sign_hamming, compute_layer_wave_alphas, diagnose_teacher_bwd_gradients,
    evaluate, init_from_zasp_checkpoint, init_gptq_q10, layer_wave_windows, magnitude_probes, make_optimizer, mobility_stats,
    prepare_student, q10_byte_census, quantized_modules, set_layer_temp, train_step, transplant_bonsai,
)
from src.binary17b_lab import _evaluation_weights, _forward_with_decoder_states
from src.wave23_gird import gram_mse_nonsink, linear_cka_nonsink, subsample_nonsink_indices
from src.gguf_q10 import (
    BONSAI_VOCAB_SIZE, bonsai_17b_mapping, load_bonsai_17b_into_qwen3, read_gguf_metadata_and_tensors,
)
from src.quarot_q10 import RotatedFinalRMSNorm, enable_unrotated_tied_vocab, prepare_quarot_student

MODELS = Path("models")
TEACHER = MODELS / "Qwen3-1.7B"
BONSAI = MODELS / "Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf"
BONSAI_FILE_BYTES = 248_302_272
BONSAI_PAYLOAD_BYTES = 242_357_152
POOL_DATA = ROOT / "pool-workspace/data" if (ROOT / "pool-workspace/data").is_dir() else ROOT / "data"
DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")


def read_eval_windows(path, *, seq_len, per_domain, vocab_size, domains=DOMAINS):
    splits = torch.load(path, map_location="cpu", weights_only=True)
    windows = {}
    for domain in domains:
        rows = splits[domain]
        if rows.ndim != 2 or rows.size(1) < seq_len or rows.is_floating_point():
            raise ValueError(f"Expected rows of at least {seq_len} integer tokens in {domain}")
        length = rows.size(1) // seq_len * seq_len
        chunks = rows[:, :length].reshape(-1, seq_len)
        if len(chunks) < per_domain:
            raise ValueError(f"{domain} supplies only {len(chunks)} windows of length {seq_len}")
        # Spread windows across the original rows without crossing source window boundaries.
        indices = torch.arange(per_domain) * len(chunks) // per_domain
        ids = chunks[indices].long()
        if ids.min() < 0 or ids.max() >= vocab_size:
            raise ValueError(f"{domain} includes IDs outside the evaluation vocabulary")
        windows[domain] = ids.contiguous()
    return windows


class TokenStream:
    def __init__(self, path, *, vocab_size, total_tokens):
        if path.is_dir():
            path = path / "binary8b_train_tokens.bin"
        size = path.stat().st_size
        if size % 4 or size // 4 < total_tokens:
            raise ValueError(f"{path} cannot supply {total_tokens} little-endian uint32 tokens")
        self.tokens = np.memmap(path, dtype="<u4", mode="r", shape=(total_tokens,))
        if int(self.tokens.max()) >= vocab_size:
            raise ValueError(f"{path} contains IDs outside the training vocabulary in the requested prefix")

    def batches(self, offset, count, seq_len, batch_size, device):
        ids = torch.from_numpy(self.tokens[offset:offset + count].astype(np.int64)).reshape(-1, seq_len)
        return [batch.to(device) for batch in ids.split(batch_size)]


def training_step_batches(stream, args, offset, count, step, device):
    length = args.seq_lens[step % len(args.seq_lens)]
    batch_size = min(args.batch_size, max(1, args.step_tokens // length))
    return stream.batches(offset, count, length, batch_size, device)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def configure_phase(modules, optimizer, args, tokens, step_tokens, *, force_hard=False):
    if args.mode != "squeeze_atanh":
        return
    squeeze_end = args.total_tokens * args.squeeze_frac
    anneal_end = args.total_tokens * (1 - args.hard_frac)
    if tokens < squeeze_end and not force_hard:
        return
    for module in modules:
        if module.mode == "squeeze_atanh" and module.phase == "squeeze":
            module.enter_anneal_phase()
            # Adam moments are in u coordinates before the inverse transform.
            optimizer.state.pop(module.theta, None)
    if tokens >= anneal_end or force_hard:
        for module in modules:
            if module.mode == "squeeze_atanh" and module.phase == "anneal":
                module.enter_hard_phase()
        return
    # Use the first and last planned anneal steps for the requested endpoints.
    first = math.ceil(squeeze_end / step_tokens) * step_tokens
    last = max(first, (math.ceil(anneal_end / step_tokens) - 1) * step_tokens)
    progress = min(1.0, max(0.0, (tokens - first) / max(1, last - first)))
    temperature = args.t_start * (args.t_end / args.t_start) ** progress
    for module in modules:
        if module.mode == "squeeze_atanh" and module.phase == "anneal":
            module.set_anneal(temperature, args.noise_start * (1 - progress))


def progressive_hard_start_step(args, tokens, steps, step_tokens):
    # Eval rungs can end a step early, so count updates within each interval.
    threshold = math.ceil(args.total_tokens * (1 - args.hard_frac))
    for rung in args.eval_rungs:
        if rung <= tokens:
            continue
        steps += math.ceil(max(0, min(threshold, rung) - tokens) / step_tokens)
        if rung >= threshold:
            break
        tokens = rung
    return steps


def progressive_layer_ends(student, hard_frac):
    modules = set(quantized_modules(student))
    layer_indices = {}
    for name, module in student.named_modules():
        if module in modules and module.mode == "prog_dualscale":
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            layer_indices[module] = int(match[1]) if match else None
    last_layer = max((layer for layer in layer_indices.values() if layer is not None), default=0)
    return {module: 1.0 - hard_frac if layer is None else 0.35 + 0.50 * (layer / max(1, last_layer))
            for module, layer in layer_indices.items()}


def configure_progressive_phase(modules, args, step, hard_start_step, *, tokens=0, layer_ends=None):
    if layer_ends is not None:
        progress = tokens / args.total_tokens if args.total_tokens else 0.0
        sharpness_ratio = args.prog_t_end / args.prog_t_start
        for module, end in layer_ends.items():
            if module.phase != "progressive":
                continue
            if progress >= end:
                module.enter_hard_phase()
            else:
                p = min(1.0, progress / max(end, 1e-6))
                module.set_prog_t(args.prog_t_start * sharpness_ratio ** p)
        return

    for module in modules:
        if module.mode != "prog_dualscale" or module.phase != "progressive":
            continue
        if args.hard_frac > 0 and step >= hard_start_step:
            module.enter_hard_phase()
        else:
            p = step / max(1, hard_start_step - 1)
            module.set_prog_t(args.prog_t_start * (args.prog_t_end / args.prog_t_start) ** p)


def pgd_enter_tokens(num_layers, milestones, stage_tokens, suffix_milestones=None):
    if not milestones or not 0 <= milestones[0] <= milestones[-1] < num_layers or any(
        a >= b for a, b in zip(milestones, milestones[1:])
    ):
        raise ValueError(f"--pgd-milestones must increase strictly within [0, {num_layers - 1}]")
    boundaries = (0, *(frontier + 1 for frontier in milestones), num_layers + 1)
    # The last entry controls the head and final norm. They enter with the first
    # active suffix, or at full depth for prefix-only PGD.
    entries = [stage * stage_tokens for stage, (first, end) in enumerate(
        zip(boundaries, boundaries[1:])) for _ in range(first, end)]
    if suffix_milestones is not None:
        validate_pgd_suffix_milestones(milestones, suffix_milestones)
        for stage, suffix_start in enumerate(suffix_milestones):
            if suffix_start > num_layers:
                raise ValueError(f"--pgd-bidir-suffix-milestones must be within [0, {num_layers}]")
            if suffix_start < num_layers:
                for index in range(suffix_start, num_layers + 1):
                    entries[index] = min(entries[index], stage * stage_tokens)
    return tuple(entries)


def validate_pgd_suffix_milestones(milestones, suffix_milestones):
    if milestones is None or len(milestones) != len(suffix_milestones):
        raise ValueError("--pgd-bidir-suffix-milestones must have one entry per --pgd-milestones stage")
    if any(frontier >= suffix for frontier, suffix in zip(milestones, suffix_milestones, strict=True)):
        raise ValueError("Bidirectional PGD requires disjoint prefix and suffix layers at every stage")


def configure_pgd_phase(student, args, tokens, enter_tokens, *, freeze_prior=False, gap=None):
    prefix_end = len(args.pgd_milestones) * args.pgd_stage_tokens
    full_depth_ramp = (args.total_tokens - prefix_end) * (1.0 - args.hard_frac)
    ramp_tokens = args.pgd_layer_ramp_tokens or max(1, int(round(full_depth_ramp)))
    force_hard = tokens >= prefix_end + full_depth_ramp
    completed_sharp = freeze_prior and args.pgd_freeze_mode == "completed_sharp"
    stage_ramp = args.pgd_stage_tokens * (1.0 - args.hard_frac)
    layers = (*student.model.layers, student.lm_head)
    for index, (layer, entry) in enumerate(zip(layers, enter_tokens, strict=True)):
        if gap is not None and gap[0] <= index < gap[1]:
            continue
        age = tokens - entry
        if completed_sharp and entry < prefix_end and age >= 0:
            if age >= stage_ramp:
                # Already hard layers are skipped, including through freezing and unfreezing.
                set_layer_temp(layer, args.prog_t_end, hard=True)
            else:
                p = age / stage_ramp
                set_layer_temp(layer, args.prog_t_start * (args.prog_t_end / args.prog_t_start) ** p)
            continue
        frozen = False
        if freeze_prior and entry < prefix_end and age >= args.pgd_stage_tokens:
            frozen = tokens < prefix_end
            age = args.pgd_stage_tokens + max(0, tokens - prefix_end)
        if age < 0:
            set_layer_temp(layer, args.prog_t_start)
        elif args.hard_frac > 0 and (age >= ramp_tokens or force_hard):
            # Entering the hard phase can project latents in place.
            set_layer_temp(layer, args.prog_t_end, hard=not frozen)
        else:
            p = min(1.0, age / ramp_tokens)
            set_layer_temp(layer, args.prog_t_start * (args.prog_t_end / args.prog_t_start) ** p)


def pgd_parameter_entries(student, enter_tokens):
    layers = (*student.model.layers, student.lm_head)
    entries = {param: entry for layer, entry in zip(layers, enter_tokens, strict=True)
               for param in layer.parameters()}
    # The final norm and head first participate in the same loss.
    entries.update((param, enter_tokens[-1]) for param in student.model.norm.parameters())
    return entries


def configure_layer_wave(student, args, tokens, finish_tokens):
    layers = student.model.layers
    alphas = compute_layer_wave_alphas(len(layers), tokens, finish_tokens, args.layer_wave, args.wave_window_frac)
    if args.mode != "prog_dualscale":
        return alphas
    if args.wave_temp_schedule == "linear_alpha":
        for layer, alpha in zip(layers, alphas, strict=True):
            t = args.prog_t_start + (args.prog_t_end - args.prog_t_start) * alpha
            set_layer_temp(layer, t, hard=alpha == 1.0)
        vocab_progress = 1.0 if tokens >= finish_tokens else tokens / finish_tokens
        t = args.prog_t_start + (args.prog_t_end - args.prog_t_start) * vocab_progress
        set_layer_temp(student.lm_head, t, hard=vocab_progress == 1.0)
        return alphas

    hard_start_tokens = args.total_tokens * (1.0 - args.hard_frac)
    hard = args.hard_frac > 0 and tokens >= hard_start_tokens

    def sharpness(start_tokens):
        if hard:
            return args.prog_t_end
        progress = min(1.0, max(0.0, (tokens - start_tokens) / max(1.0, hard_start_tokens - start_tokens)))
        return args.prog_t_start * (args.prog_t_end / args.prog_t_start) ** progress

    windows = layer_wave_windows(len(layers), args.layer_wave, args.wave_window_frac)
    for layer, alpha, (start, _) in zip(layers, alphas, windows, strict=True):
        if alpha == 0.0:
            set_layer_temp(layer, args.prog_t_start)
        else:
            set_layer_temp(layer, sharpness(start * finish_tokens), hard=hard)
    set_layer_temp(student.lm_head, sharpness(0.0), hard=hard)
    return alphas


def wave_aux_scale(args, tokens, finish_tokens):
    if args.wave_aux_decay_frac == 0.0:
        return 1.0
    decay_end = args.wave_aux_decay_frac * args.total_tokens
    decay_start = finish_tokens if finish_tokens < decay_end else 0.0
    if tokens >= decay_end:
        return 0.0
    if tokens <= decay_start:
        return 1.0
    progress = (tokens - decay_start) / (decay_end - decay_start)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def configure_lr(optimizer, args, tokens, *, pgd_prefix_end=None):
    pgd_warmup = pgd_prefix_end is not None and (args.pgd_layer_warmup_steps or args.pgd_switch_warmup_steps)
    scheduled = args.lr_schedule in ("cosine", "wsd")
    if not scheduled and not pgd_warmup:
        return
    warmup = args.warmup_frac * args.total_tokens
    decay_start = warmup
    if args.lr_schedule == "wsd":
        decay_start = args.total_tokens * (1 - args.wsd_decay_frac)
    if not scheduled:
        ratio = 1.0
    elif tokens < warmup:
        ratio = tokens / warmup
    elif args.lr_schedule == "wsd" and (args.wsd_decay_frac == 0 or tokens < decay_start):
        ratio = 1.0
    else:
        decay = args.total_tokens - decay_start
        progress = min(1.0, (tokens - decay_start) / decay) if decay else 1.0
        ratio = args.min_lr_ratio + (1 - args.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    if pgd_warmup and args.pgd_switch_warmup_steps and tokens >= args.pgd_stage_tokens:
        last_switch = min(tokens // args.pgd_stage_tokens * args.pgd_stage_tokens, pgd_prefix_end)
        age = (tokens - last_switch) / args.step_tokens
        ratio *= min(1.0, (age + 1) / args.pgd_switch_warmup_steps)
    for group in optimizer.param_groups:
        lr = group["initial_lr"] * ratio
        if pgd_warmup and args.pgd_layer_warmup_steps:
            entry = group["pgd_entry_tokens"]
            # Prefix PGD can already update tied vocab scales through the embedding.
            if tokens >= entry:
                age = (tokens - entry) / args.step_tokens
                lr *= min(1.0, (age + 1) / args.pgd_layer_warmup_steps)
        group["lr"] = lr


def active_lowrank_for_tokens(args, tokens):
    if args.lowrank_ranks is None:
        return None
    progress = tokens / args.total_tokens if args.total_tokens else 0.0
    return max(rank for rank, fraction in zip(args.lowrank_ranks, args.lowrank_stage_fracs)
               if progress >= fraction)


def gird_weight_schedule(weight, args, tokens):
    if weight <= 0.0 or tokens >= args.total_tokens:
        return 0.0
    if args.gird_decay == "constant":
        return weight
    return weight * 0.5 * (1 + math.cos(math.pi * tokens / args.total_tokens))


@torch.no_grad()
def wave23_gird_evaluation(student, teacher, windows, device, layers, subsample):
    values = {}
    with _evaluation_weights(student, hard=True):
        for domain, rows in windows.items():
            ids = rows[:4].to(device)
            _, teacher_states = _forward_with_decoder_states(teacher.model, ids)
            _, student_states = _forward_with_decoder_states(student.model, ids)
            indices = subsample_nonsink_indices(ids.size(1), subsample, device=device)
            values[domain] = {
                str(layer): {
                    "linear_cka": float(1.0 - linear_cka_nonsink(
                        student_states[layer], teacher_states[layer], indices)),
                    "gram_mse": float(gram_mse_nonsink(
                        student_states[layer], teacher_states[layer], indices)),
                    "windows": len(ids),
                }
                for layer in layers
            }
    return values


def hidden_cos_schedule(args, tokens):
    if args.hidden_cos_weight == 0.0:
        return 0.0
    decay_tokens = args.hidden_cos_decay_frac * args.total_tokens
    if tokens >= decay_tokens:
        return 0.0
    progress = tokens / decay_tokens
    return args.hidden_cos_weight * 0.5 * (1 + math.cos(math.pi * progress))


def phase2_attn_schedule(args, tokens, prefix_end):
    weight = args.phase2_attn_cos_weight
    if weight <= 0.0 or tokens < prefix_end:
        return 0.0
    if args.phase2_attn_decay == "constant":
        return weight
    if tokens >= args.total_tokens:
        return 0.0
    progress = (tokens - prefix_end) / (args.total_tokens - prefix_end)
    return weight * 0.5 * (1.0 + math.cos(math.pi * progress))


def teacher_bwd_lambda_schedule(args, tokens):
    lam = args.teacher_bwd_lambda
    if lam == 0.0:
        return 0.0
    hold = args.total_tokens * args.teacher_bwd_hold_frac
    zero = args.total_tokens * args.teacher_bwd_zero_frac
    if tokens <= hold:
        return lam
    if tokens >= zero:
        return 0.0
    return lam * (zero - tokens) / (zero - hold)


def save_checkpoint(path, student, *, tokens, steps, optimizer=None, hard_start_step=None, rungs=None,
                    train_seconds=0.0, flips=0, flip_backs=0, last_kl=None, prev_signs=None,
                    bcs_history=None, step_history=None, full_eq_tokens=None, pgd_history=None,
                    pgd_rng_state=None, pgd_lba_event=None):
    modules = set(quantized_modules(student))
    phases = {name: (module.phase, module.temperature, module.noise_std)
              for name, module in student.named_modules() if module in modules}
    prog_t = {name: student.get_submodule(name).prog_t for name in phases
              if student.get_submodule(name).mode == "prog_dualscale"}
    checkpoint = dict(state_dict=student.state_dict(), quarot=isinstance(student.model.norm, RotatedFinalRMSNorm),
                      mode=student.model.layers[0].self_attn.q_proj.mode,
                      quantize_vocab=student.model.embed_tokens in modules,
                      tokens=tokens, steps=steps, phases=phases, prog_t=prog_t,
                      full_eq_tokens=float(tokens) if full_eq_tokens is None else full_eq_tokens,
                      optimizer_state=optimizer.state_dict() if optimizer is not None else None,
                      hard_start_step=hard_start_step, rungs=deepcopy(rungs), train_seconds=train_seconds,
                      flips=flips, flip_backs=flip_backs, last_kl=last_kl)
    if isinstance(student.model.norm, RotatedFinalRMSNorm) and not getattr(
            student.model.norm, "rotate_output", True):
        checkpoint["unrotated_vocab"] = True
    if prev_signs is not None:
        checkpoint["prev_signs"] = prev_signs
    if bcs_history is not None:
        checkpoint["bcs_history"] = bcs_history
    if step_history is not None:
        checkpoint["step_history"] = step_history
    if pgd_history is not None:
        checkpoint["pgd_history"] = pgd_history
    if pgd_rng_state is not None:
        checkpoint["pgd_rng_state"] = pgd_rng_state
    if pgd_lba_event is not None:
        checkpoint["pgd_lba_event"] = pgd_lba_event
    for setting, default in (("prog_normalizer", "tanh"), ("rho_norm_min", DEFAULT_RHO_NORM_MIN)):
        values = {name: value for name in phases
                  if (value := getattr(student.get_submodule(name), setting)) != default}
        if values:
            checkpoint[setting] = values
    frozen_scales = {name: scale for name in prog_t
                     if (scale := student.get_submodule(name)._frozen_hard_analytical_scale) is not None}
    if frozen_scales:
        checkpoint["frozen_hard_analytical_scales"] = frozen_scales
    lowrank = {name: dict(ranks=module.lowrank_ranks, active_rank=module.active_rank)
               for name, module in student.named_modules() if module in modules and module.lowrank_ranks is not None}
    if lowrank:
        checkpoint["lowrank"] = lowrank
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def restore_quantized_phases(student, checkpoint, *, truncated_vocab_size=None):
    normalizers = checkpoint.get("prog_normalizer", {})
    minima = checkpoint.get("rho_norm_min", {})
    if normalizers or minima:
        for name in checkpoint["phases"]:
            student.get_submodule(name).set_prog_normalizer(
                normalizers.get(name, "tanh"), minima.get(name, DEFAULT_RHO_NORM_MIN))
    for name, (phase, temperature, noise_std) in checkpoint.get("phases", {}).items():
        module = student.get_submodule(name)
        module.phase = phase
        module.set_anneal(temperature, noise_std)
    for name, t in checkpoint.get("prog_t", {}).items():
        student.get_submodule(name).set_prog_t(t)
    for module in quantized_modules(student):
        module._frozen_hard_analytical_scale = None
    for name, scale in checkpoint.get("frozen_hard_analytical_scales", {}).items():
        module = student.get_submodule(name)
        if truncated_vocab_size is not None and name in ("model.embed_tokens", "lm_head"):
            scale = scale[:truncated_vocab_size]
        if (module.mode, module.phase) != ("prog_dualscale", "hard") or scale.shape != module.s0.shape:
            raise ValueError(f"Invalid frozen hard analytical scale for {name}")
        module._frozen_hard_analytical_scale = scale.to(module.s0)
        module.freeze_hard_analytical_scale = True


def restore_lowrank_stages(student, checkpoint):
    stages = checkpoint.get("lowrank", {})
    modules = set(quantized_modules(student))
    expected = {name: module for name, module in student.named_modules()
                if module in modules and module.lowrank_ranks is not None}
    if stages.keys() != expected.keys() or any(tuple(stages[name]["ranks"]) != module.lowrank_ranks
                                              for name, module in expected.items()):
        raise ValueError("Checkpoint low-rank stages must match --lowrank-ranks")
    for name, module in expected.items():
        module.set_active_rank(stages[name]["active_rank"])


def load_checkpoint(path, student, *, total_tokens, seq_len, optimizer=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    saved_quarot = checkpoint.get("quarot", False)
    quarot = isinstance(student.model.norm, RotatedFinalRMSNorm)
    if saved_quarot != quarot:
        raise ValueError(f"Checkpoint --quarot mismatch (saved {saved_quarot}, current {quarot})")
    tokens = checkpoint["tokens"]
    if type(tokens) is not int or not 0 <= tokens <= total_tokens or tokens % seq_len:
        raise ValueError("Checkpoint tokens must fit the run's token budget and align to full sequences")
    restore_lowrank_stages(student, checkpoint)
    student.load_state_dict(checkpoint["state_dict"])
    restore_quantized_phases(student, checkpoint)
    opt_state = checkpoint.get("optimizer_state")
    if optimizer is not None and opt_state is not None:
        optimizer.load_state_dict(opt_state)
    return dict(tokens=tokens, steps=checkpoint.get("steps", 0), optimizer_state=opt_state,
                hard_start_step=checkpoint.get("hard_start_step"), rungs=checkpoint.get("rungs"),
                train_seconds=checkpoint.get("train_seconds", 0.0), flips=checkpoint.get("flips", 0),
                flip_backs=checkpoint.get("flip_backs", 0), last_kl=checkpoint.get("last_kl"),
                prev_signs=checkpoint.get("prev_signs"), bcs_history=checkpoint.get("bcs_history"),
                step_history=checkpoint.get("step_history"),
                full_eq_tokens=checkpoint.get("full_eq_tokens", float(tokens)),
                pgd_history=checkpoint.get("pgd_history"), pgd_rng_state=checkpoint.get("pgd_rng_state"),
                pgd_lba_event=checkpoint.get("pgd_lba_event"))


def checkpoint_mode(archive, state, body, mode, *, hard_eval=False):
    phase = archive.get("phases", {}).get(body, (None,))[0]
    saved_mode = archive.get("mode", archive.get("config", {}).get("mode"))
    if saved_mode is not None:
        detected = saved_mode
    elif f"{body}.g_ema" in state:
        detected = "bop2"
    elif f"{body}.signs" in state:
        detected = "ctrl_zeroflip"
    elif archive.get("prog_t") or phase == "progressive":
        detected = "prog_dualscale"
    elif phase in ("squeeze", "anneal"):
        detected = "squeeze_atanh"
    elif hard_eval and phase == "hard" and mode is None:
        # Legacy hard STE and squeeze checkpoints use the same hard forward.
        detected = "hard_ste"
    else:
        if mode is None:
            raise ValueError("Checkpoint does not identify its hard-phase latent mode. Supply --mode.")
        return mode
    if mode is not None and mode != detected:
        raise ValueError(f"--mode {mode} conflicts with checkpoint mode {detected}")
    return detected


@torch.no_grad()
def restore_checkpoint_student(checkpoint, model_dir, *, mode=None, freeze_vocab_signs=None, max_vocab_size=None,
                               include_optimizer_state=False, hard_eval=False):
    """Restore a complete lab student on CPU using only the teacher config."""
    archive = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = archive.pop("state_dict")
    saved_config = archive.get("config", {})
    saved_quarot = bool(archive.get("quarot", saved_config.get("quarot", False)))
    config = Qwen3Config.from_pretrained(model_dir, local_files_only=True)
    config.dtype = torch.bfloat16
    vocab_prefix = "model.embed_tokens."
    quantize_vocab = archive.get("quantize_vocab", saved_config.get("quantize_vocab", f"{vocab_prefix}s0" in state))
    vocab_key = "s0" if quantize_vocab else "weight"
    checkpoint_vocab_size = state[f"{vocab_prefix}{vocab_key}"].size(0)
    vocab_size = checkpoint_vocab_size if max_vocab_size is None else min(config.vocab_size, max_vocab_size)
    if not 0 < vocab_size <= checkpoint_vocab_size <= config.vocab_size:
        raise ValueError(f"Checkpoint vocabulary {checkpoint_vocab_size} does not cover the requested "
                         f"vocabulary {vocab_size} or exceeds the teacher vocabulary {config.vocab_size}")
    with torch.device("meta"):
        teacher = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16)
        mode = checkpoint_mode(archive, state, next(body_paths(teacher)), mode, hard_eval=hard_eval)
        frozen = f"{vocab_prefix}signs" in state and f"{vocab_prefix}g_ema" not in state
        if quantize_vocab and mode == "ctrl_zeroflip":
            # This mode stores fixed signs with either setting of the training flag.
            frozen = True if freeze_vocab_signs is None else freeze_vocab_signs
        elif freeze_vocab_signs is not None and freeze_vocab_signs != frozen:
            raise ValueError("--freeze-vocab-signs setting conflicts with checkpoint vocabulary state")
        stages = archive.get("lowrank", {})
        lowrank_ranks = next(iter(stages.values()))["ranks"] if stages else None
        student = prepare_student(teacher, mode, vocab_size=vocab_size, freeze_vocab_signs=frozen,
                                  quantize_vocab=quantize_vocab, lowrank_ranks=lowrank_ranks)
        if saved_quarot:
            # All rotations are already in the saved state. Only the final norm changes the layout.
            student.model.norm = RotatedFinalRMSNorm(student.model.norm)

    if checkpoint_vocab_size > vocab_size:
        for key, tensor in state.items():
            if key.startswith((vocab_prefix, "lm_head.")) and key.rsplit(".", 1)[-1] != "x2_ema":
                state[key] = tensor[:vocab_size]
    student.load_state_dict(state, strict=True, assign=True)
    saved_unrotated_vocab = bool(archive.get("unrotated_vocab", False))
    if saved_unrotated_vocab:
        if not saved_quarot or not quantize_vocab:
            raise ValueError("An unrotated vocabulary checkpoint requires QuaRot and quantized vocabulary")
        enable_unrotated_tied_vocab(student)
    if not quantize_vocab:
        student.tie_weights()
    restore_lowrank_stages(student, archive)
    restore_quantized_phases(student, archive,
                             truncated_vocab_size=vocab_size if checkpoint_vocab_size > vocab_size else None)
    with torch.device("cpu"):
        student.model.rotary_emb = type(student.model.rotary_emb)(student.config)
    audit = dict(mode=mode, freeze_vocab_signs=frozen, quarot=saved_quarot, quantize_vocab=quantize_vocab,
                 checkpoint_vocab_size=checkpoint_vocab_size, tokens=archive["tokens"], steps=archive.get("steps", 0),
                 unrotated_vocab=saved_unrotated_vocab)
    if include_optimizer_state:
        audit["optimizer_state"] = archive.get("optimizer_state")
    return student, audit


def run_bonsai(args, teacher, windows, device, report):
    if args.eval_vocab_size > BONSAI_VOCAB_SIZE:
        raise ValueError("The evaluation vocabulary exceeds Bonsai's GGUF vocabulary")
    _, infos, data_start = read_gguf_metadata_and_tensors(args.bonsai_gguf)
    payload = sum(info.nbytes for info in infos.values())
    report.update(bonsai_file_bytes=args.bonsai_gguf.stat().st_size, bonsai_payload_bytes=payload,
                  bonsai_data_start=data_start, bonsai={})
    probes = magnitude_probes(teacher)
    for use_yarn in (False, True):
        print(f"Evaluating Bonsai use_yarn={use_yarn}", flush=True)
        model = load_bonsai_17b_into_qwen3(args.bonsai_gguf, args.teacher, use_yarn=use_yarn)
        if not use_yarn:
            mapping = bonsai_17b_mapping(infos, model)
            report["forensics"] = bonsai_forensics(args.bonsai_gguf, teacher, mapping, probes)
            teacher.to(device)
            teacher_cache = cache_eval_teacher(teacher, windows, device, args.eval_batch_size)
        model.to(device)
        report["bonsai"]["yarn" if use_yarn else "no_yarn"] = evaluate(
            model, teacher, windows, teacher_cache, device=device, vocab_size=args.eval_vocab_size,
            batch_size=args.eval_batch_size, chunk_positions=args.kl_chunk_positions)
        write_report(args.output, report)
        del model


def run_training(args, teacher, windows, device, report, start):
    if args.train_vocab_size > teacher.config.vocab_size:
        raise ValueError("The training vocabulary exceeds the teacher vocabulary")
    prepare_kwargs = dict(vocab_size=args.train_vocab_size, quantize_vocab=args.quantize_vocab,
                          freeze_vocab_signs=args.freeze_vocab_signs, init_scale_mult=args.init_scale_mult,
                          anneal_grad_floor=args.anneal_grad_floor, lat_clip=args.lat_clip,
                          hard_margin_cap=args.hard_margin_cap, hard_margin_cap_mode=args.hard_margin_cap_mode,
                          squeeze_bound=args.squeeze_bound, beta_x=args.beta_x, prog_t=args.prog_t_start,
                          lat_init_power=args.lat_init_power, grad_floor_mode=args.grad_floor_mode,
                          freeze_hard_analytical_scale=args.freeze_hard_analytical_scale,
                          prog_normalizer=args.prog_normalizer, rho_skip_qk=args.rho_skip_qk,
                          rho_norm_min=args.rho_norm_min,
                          lowrank_ranks=args.lowrank_ranks)
    wave_enabled = args.layer_wave != "none"
    wave_finish_tokens = args.wave_finish_tokens or args.total_tokens * args.wave_finish_frac
    wave_weights = (args.wave_norm_loss_weight, args.wave_cos_weight, args.wave_attn_cos_weight)
    num_layers = len(teacher.model.layers)
    if args.phase2_attn_cos_weight > 0.0 and any(index >= num_layers for index in args.phase2_attn_layers):
        raise ValueError(f"--phase2-attn-layers must be within the teacher's {num_layers} decoder layers")
    pgd_enabled = args.pgd_milestones is not None
    suffix_milestones = args.pgd_bidir_suffix_milestones
    enter_tokens = (pgd_enter_tokens(num_layers, args.pgd_milestones, args.pgd_stage_tokens, suffix_milestones)
                    if pgd_enabled else None)
    prefix_end = len(args.pgd_milestones) * args.pgd_stage_tokens if pgd_enabled else 0
    align_teacher = args.quarot and ((pgd_enabled and not args.pgd_staggered_kl)
                                    or (wave_enabled and args.wave_align_teacher_quarot))
    if align_teacher:
        # Match the student's existing QuaRot initialization, including its value-head rotation.
        reference = apply_quarot_r1(
            teacher, inplace=False, wrap_final_norm=False, include_v_o_head_hadamard=True,
        )
        student = prepare_student(reference, args.mode, **prepare_kwargs)
        student.model.norm = RotatedFinalRMSNorm(student.model.norm)
        reference.model.norm = RotatedFinalRMSNorm(reference.model.norm)
    elif args.quarot:
        student, reference = prepare_quarot_student(teacher, args.mode, return_reference=True, **prepare_kwargs)
    else:
        student = prepare_student(teacher, args.mode, **prepare_kwargs)
        reference = teacher
    resume = (load_checkpoint(args.resume_from, student, total_tokens=(2**63 - 1 if args.fresh_resume else args.total_tokens), seq_len=args.seq_len)
              if args.resume_from else {})
    if args.fresh_resume:
        report["parent_checkpoint_tokens"] = resume["tokens"]
        resume = {}
    tokens, steps = resume.get("tokens", 0), resume.get("steps", 0)
    # Accumulate integer layer-tokens so rung splits cannot introduce rounding drift.
    layer_tokens = round(resume.get("full_eq_tokens", tokens) * num_layers)
    full_eq_tokens = layer_tokens / num_layers
    if args.resume_from:
        report["resume_tokens"] = tokens
    if wave_enabled:
        report["wave_finish_tokens"] = wave_finish_tokens
        report["step_history"] = resume.get("step_history") or []
    if pgd_enabled:
        report["pgd_prefix_end_tokens"] = prefix_end
        report["pgd_history"] = resume.get("pgd_history") or []
    if resume.get("pgd_lba_event") is not None:
        report["pgd_lba_event"] = resume["pgd_lba_event"]
    probes = magnitude_probes(reference)
    use_gptq = args.init_gptq_q10 and not args.resume_from
    calib_tokens = args.gptq_calib_seqs * args.seq_len if use_gptq else 0
    stream_tokens = max(calib_tokens, args.total_tokens if tokens < args.total_tokens else 0)
    if args.bcs_every_tokens and tokens < args.total_tokens:
        stream_tokens = max(stream_tokens, args.total_tokens + args.bcs_heldout_tokens)
    stream = (TokenStream(args.train_tokens, vocab_size=args.train_vocab_size, total_tokens=stream_tokens)
              if stream_tokens else None)
    if args.gradient_checkpointing and args.mode in ("hard_ste", "squeeze_atanh", "prog_dualscale"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    census = q10_byte_census(student)
    if census["total_bytes"] > BONSAI_PAYLOAD_BYTES and (args.bcs_every_tokens or
            (args.quantize_vocab and args.train_vocab_size == BONSAI_VOCAB_SIZE)):
        raise ValueError("The Q1_0 tensor payload exceeds the Bonsai payload at the matched vocabulary")
    report["byte_census"] = dict(**census, bonsai_payload_bytes=BONSAI_PAYLOAD_BYTES,
                                 bonsai_file_bytes=BONSAI_FILE_BYTES,
                                 within_bonsai_payload=census["total_bytes"] <= BONSAI_PAYLOAD_BYTES)

    if align_teacher:
        teacher_cache = cache_eval_teacher(teacher.to(device), windows, device, args.eval_batch_size)
        teacher.cpu()
    student.to(device)
    if not args.quarot:
        teacher.to(device)
    if use_gptq:
        init_start = time.monotonic()
        calib_windows, = stream.batches(0, calib_tokens, args.seq_len, args.gptq_calib_seqs, device)
        report["gptq_flip_frac"] = init_gptq_q10(student, reference.to(device), calib_windows, device, args.gptq_damp)
        if args.quarot and not align_teacher:
            reference.cpu()
        report["gptq_init_sec"] = time.monotonic() - init_start
    if align_teacher:
        reference.to(device)
    elif args.quarot:
        teacher.to(device)
    train_teacher = reference if align_teacher else teacher
    if not args.resume_from:
        if args.init_zasp_checkpoint:
            report["zasp_init"] = init_from_zasp_checkpoint(student, args.init_zasp_checkpoint,
                                                           load_vocab=not args.init_zasp_skip_vocab)
        transplant_bonsai(student, args.bonsai_gguf, signs=args.oracle_bonsai_signs,
                          scales=args.oracle_bonsai_scales)
    teacher_bwd_modules = []
    if args.teacher_bwd_lambda > 0.0:
        attach_teacher_backward_reference(student, reference)
        teacher_bwd_modules = [student.get_submodule(path) for path in body_paths(student)]
        for module in teacher_bwd_modules:
            module.teacher_bwd_renorm = bool(args.teacher_bwd_renorm)
    if args.bcs_every_tokens:
        for module in quantized_modules(student):
            if module.mode == "prog_dualscale":
                module.freeze_hard_analytical_scale = True
                if module.phase == "progressive":
                    module.enter_hard_phase()
                if module._frozen_hard_analytical_scale is None:
                    module._frozen_hard_analytical_scale = module._analytical_scale()
            if hasattr(module, "w_lat"):
                module.w_lat.requires_grad_(False)
    parameter_entries = (pgd_parameter_entries(student, enter_tokens)
                         if pgd_enabled and (args.pgd_staggered_kl or args.pgd_layer_warmup_steps
                                             or args.pgd_freeze_prior) else None)
    optimizer = make_optimizer(student, lr=args.lr, scale_lr=args.scale_lr,
                               norm_lr=args.norm_lr, scale_wd=args.scale_wd, lat_wd=args.lat_wd,
                               lowrank_lr=args.lowrank_lr,
                               beta2=args.beta2, lat_opt=args.lat_opt, spectral_beta_nu=args.spectral_beta_nu,
                               spectral_noise_scale=args.spectral_noise_scale,
                               spectral_rms_match=args.spectral_rms_match,
                               spectral_fixed_rms=args.spectral_fixed_rms,
                               muon_rms_scale=args.muon_rms_scale, muon_depth_mult=args.muon_depth_mult,
                               pgd_parameter_entries=parameter_entries if args.pgd_layer_warmup_steps else None)
    opt_state = resume.pop("optimizer_state", None)
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
    del opt_state
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    if not align_teacher:
        teacher_cache = cache_eval_teacher(teacher, windows, device, args.eval_batch_size)
    modules = quantized_modules(student)
    lowrank_modules = [module for module in modules if module.lowrank_ranks is not None]
    body = modules[0]
    step_tokens = args.step_tokens
    hard_start_step = layer_ends = None
    if args.layer_stagger_anneal:
        layer_ends = progressive_layer_ends(student, args.hard_frac)
    elif args.mode == "prog_dualscale" and not (wave_enabled or pgd_enabled):
        hard_start_step = resume.get("hard_start_step")
        if hard_start_step is None:
            hard_start_step = progressive_hard_start_step(args, tokens, steps, step_tokens)
    start_tokens = tokens
    prior_train_seconds = resume.get("train_seconds", 0.0)
    segment_train_seconds = 0.0
    flips, flip_backs = resume.get("flips", 0), resume.get("flip_backs", 0)
    last_kl = resume.get("last_kl")
    log_hidden_cos = args.hidden_cos_weight > 0.0
    hidden_cos_weight = hidden_cos_schedule(args, tokens)
    last_hidden_cos = None
    next_eval = (rung for rung in args.eval_rungs if rung > start_tokens)
    rung_tokens = tokens
    saved_rungs = resume.get("rungs")
    report["rungs"] = saved_rungs if saved_rungs is not None else []
    for rung in report["rungs"]:
        rung.setdefault("full_eq_tokens", float(rung["tokens"]))
    if saved_rungs is not None and (tokens not in args.eval_rungs or
                                     (saved_rungs and saved_rungs[-1]["tokens"] == tokens)):
        rung_tokens = next(next_eval, None)
    prev_signs = resume.pop("prev_signs", None)
    # Legacy checkpoints at a recorded rung can establish the previous signs.
    if prev_signs is None and saved_rungs and saved_rungs[-1]["tokens"] == tokens:
        _, prev_signs = checkpoint_sign_hamming(student)
    if args.bcs_every_tokens:
        from src.bcs_qat import CalibrationKL, bcs_sweep, sweep_paths

        report["bcs_history"] = resume.get("bcs_history") or []
        if tokens < args.total_tokens:
            heldout = CalibrationKL(teacher, stream.batches(
                args.total_tokens, args.bcs_heldout_tokens, args.seq_len, 1, device),
                args.train_vocab_size, args.kl_chunk_positions)
    bop = dict(beta_g=args.beta_g, curv_coeff=args.curv_coeff,
               target_flip_frac=args.bop_flip_rate, min_tau=args.bop_min_tau)
    checkpoint_tokens = None
    if pgd_enabled and (rng_state := resume.get("pgd_rng_state")) is not None:
        torch.set_rng_state(rng_state["cpu"])
        if device.type == "cuda" and "cuda" in rng_state:
            torch.cuda.set_rng_state(rng_state["cuda"], device)

    def checkpoint_current_state():
        rng_state = None
        if pgd_enabled:
            rng_state = {"cpu": torch.get_rng_state()}
            if device.type == "cuda":
                rng_state["cuda"] = torch.cuda.get_rng_state(device)
        save_checkpoint(args.save_checkpoint, student, tokens=tokens, steps=steps, optimizer=optimizer,
                        hard_start_step=hard_start_step, rungs=report["rungs"],
                        train_seconds=prior_train_seconds + segment_train_seconds,
                        flips=flips, flip_backs=flip_backs, last_kl=last_kl, prev_signs=prev_signs,
                        bcs_history=report.get("bcs_history"), step_history=report.get("step_history"),
                        full_eq_tokens=full_eq_tokens, pgd_history=report.get("pgd_history"),
                        pgd_rng_state=rng_state, pgd_lba_event=report.get("pgd_lba_event"))
        if args.total_tokens == 100663296 and tokens == 50331648:
            retained = args.save_checkpoint.with_name(
                f"{args.save_checkpoint.stem}_{tokens}{args.save_checkpoint.suffix}"
            )
            temporary = retained.with_suffix(retained.suffix + ".tmp")
            shutil.copy2(args.save_checkpoint, temporary)
            temporary.replace(retained)

    if args.pgd_staggered_kl or args.pgd_freeze_prior:
        trainable_entries = {param: entry for param, entry in parameter_entries.items() if param.requires_grad}
        embed_params = set(student.model.embed_tokens.parameters())
        previous_stage = -1

    pgd_progressive = pgd_enabled and args.mode == "prog_dualscale"
    completed_sharp = pgd_progressive and args.pgd_freeze_prior and args.pgd_freeze_mode == "completed_sharp"
    while True:
        prefix_stage = tokens // args.pgd_stage_tokens if tokens < prefix_end else None
        entered_layers = args.pgd_milestones[prefix_stage] + 1 if prefix_stage is not None else num_layers
        frontier = entered_layers - 1 if prefix_stage is not None and not args.pgd_staggered_kl else None
        active_layers = num_layers if frontier is None else entered_layers
        suffix_start = (suffix_milestones[prefix_stage]
                        if suffix_milestones is not None and prefix_stage is not None else None)
        gap = None
        if suffix_start is not None:
            active_layers += num_layers - suffix_start
            gap = (entered_layers, suffix_start)
        if completed_sharp:
            # Project before freezing even when the last update straddles the hard threshold.
            configure_pgd_phase(student, args, tokens, enter_tokens, freeze_prior=True)
        if (args.pgd_staggered_kl or args.pgd_freeze_prior) and prefix_stage != previous_stage:
            for param, entry in trainable_entries.items():
                if args.pgd_freeze_prior and prefix_stage is not None:
                    param.requires_grad_(entry == prefix_stage * args.pgd_stage_tokens
                                         or (prefix_stage == 0 and param in embed_params))
                else:
                    param.requires_grad_(tokens >= entry)
            previous_stage = prefix_stage
        if pgd_progressive and not completed_sharp:
            configure_pgd_phase(student, args, tokens, enter_tokens, freeze_prior=args.pgd_freeze_prior, gap=gap)
        wave_alphas = configure_layer_wave(student, args, tokens, wave_finish_tokens) if wave_enabled else None
        if wave_enabled and args.mode == "squeeze_atanh":
            for layer, alpha in zip(student.model.layers, wave_alphas, strict=True):
                if alpha > 0:
                    configure_phase(quantized_modules(layer), optimizer, args, tokens, step_tokens,
                                    force_hard=alpha == 1.0)
            configure_phase(quantized_modules(student.lm_head), optimizer, args, tokens, step_tokens,
                            force_hard=tokens >= wave_finish_tokens)
        if layer_ends is not None:
            configure_progressive_phase(modules, args, steps, hard_start_step, tokens=tokens, layer_ends=layer_ends)
        rank = active_lowrank_for_tokens(args, tokens)
        for module in lowrank_modules:
            if rank < module.active_rank:
                raise ValueError("The low-rank schedule would deactivate a saved rank stage")
            module.set_active_rank(rank)
        current_lam = teacher_bwd_lambda_schedule(args, tokens)
        if tokens == rung_tokens:
            print(f"Evaluating {args.mode} at {tokens:,} tokens", flush=True)
            eval_head = (teacher.lm_head.weight[:args.eval_vocab_size].to(device)
                         if align_teacher else None)
            evaluations = {
                kind: evaluate(student, teacher, windows, teacher_cache, device=device,
                               vocab_size=args.eval_vocab_size, batch_size=args.eval_batch_size,
                               chunk_positions=args.kl_chunk_positions, hard=kind == "hard",
                               teacher_head_weight=eval_head)
                for kind in (("hard",) if wave_enabled else ("soft", "hard"))
            }
            del eval_head
            mobility = mobility_stats(student, reference.to(device), probes)
            hamming, prev_signs = checkpoint_sign_hamming(student, prev_signs)
            if tokens == 0:
                hamming = dict(ckpt_flip_count=0, ckpt_flip_frac=0.0)
            if args.quarot and not align_teacher:
                reference.cpu()
            rung = dict(tokens=tokens, steps=steps, phase=body.phase,
                        full_eq_tokens=full_eq_tokens,
                        temperature=body.temperature if body.phase == "anneal" else None,
                        noise_std=body.noise_std if body.phase == "anneal" else None,
                        train_sink_kl=last_kl, sink_kl_soft=evaluations.get("soft", {}).get("sink_kl"),
                        sink_kl_hard=evaluations["hard"]["sink_kl"], eval=evaluations,
                        **mobility, **hamming, flip_count=flips, flip_back_count=flip_backs,
                        train_seconds=prior_train_seconds + segment_train_seconds,
                        total_train_seconds=prior_train_seconds + segment_train_seconds,
                        elapsed_sec=time.monotonic() - start,
                        tok_per_gpu_hr=(3600 * (tokens - start_tokens) / segment_train_seconds)
                        if segment_train_seconds and device.type == "cuda" else None)
            if layer_ends is not None and any(module.phase != body.phase for module in layer_ends):
                rung["phase"] = "mixed"
            if pgd_enabled:
                rung.update(pgd_frontier_layer=frontier,
                            pgd_active_layers=active_layers if suffix_milestones is not None else entered_layers)
                if suffix_milestones is not None:
                    rung["pgd_bidir_suffix_start"] = suffix_start
                if any(module.phase != body.phase for module in modules if module.mode == args.mode):
                    rung["phase"] = "mixed"
            if wave_enabled:
                rung.update(wave_active_layers=sum(alpha > 0 for alpha in wave_alphas),
                            wave_mean_alpha=sum(wave_alphas) / len(wave_alphas))
                if args.mode == "prog_dualscale":
                    active_sharpness = [layer.self_attn.q_proj.prog_t for layer, alpha in zip(
                        student.model.layers, wave_alphas, strict=True) if alpha > 0]
                    rung["wave_mean_prog_t"] = sum(active_sharpness) / len(active_sharpness) if active_sharpness else None
                if any(module.phase != body.phase for module in modules if module.mode == args.mode):
                    rung["phase"] = "mixed"
            if lowrank_modules:
                rms = {}
                for path in probes:
                    _, _, layer, _, name = path.split(".")
                    if name in ("q_proj", "gate_proj", "down_proj"):
                        rms.setdefault(f"L{layer}", {})[name] = student.get_submodule(path).lowrank_delta_rms()
                rung.update(lowrank_active_rank=rank, lowrank_delta_rms=rms)
            if args.gird_gram_weight or args.gird_cka_weight:
                rung["gird_eval"] = wave23_gird_evaluation(
                    student, train_teacher, windows, device, args.gird_layers, args.gird_subsample)
            if log_hidden_cos:
                rung.update(hidden_cos_weight=hidden_cos_weight, train_hidden_cos=last_hidden_cos)
            if args.lat_opt in SPECTRAL_LAT_OPTIMIZERS:
                rung["spectral_updates"] = {}
                for path, stats in optimizer.spectral_diagnostics.items():
                    _, _, index, projection = path.split(".", 3)
                    median, p90, rank, rms = stats.tolist()
                    rung["spectral_updates"].setdefault(f"L{index}", {})[projection] = dict(
                        filter_weight_median=median, filter_weight_p90=p90, effective_rank=rank, update_rms=rms)
            if teacher_bwd_modules:
                rung["teacher_bwd_lambda"] = current_lam
                rung["teacher_bwd_renorm"] = args.teacher_bwd_renorm
                if (frontier is None and args.teacher_bwd_diag_batches > 0
                        and 0 < tokens < args.total_tokens and current_lam > 0.0):
                    diag_batches = windows["c4_val"][:args.teacher_bwd_diag_batches].split(1)
                    rung["teacher_bwd_gradients"] = diagnose_teacher_bwd_gradients(
                        student, train_teacher, diag_batches, vocab_size=args.train_vocab_size,
                        chunk_positions=args.kl_chunk_positions, lam=current_lam)
            sharpness = ""
            if args.mode == "prog_dualscale":
                rung["prog_t"] = body.prog_t
                sharpness = f" | prog_t {body.prog_t:.6g}"
            report["rungs"].append(rung)
            if args.save_checkpoint and args.checkpoint_on_rung and tokens > start_tokens:
                checkpoint_current_state()
                checkpoint_tokens = tokens
            report.update(status="running", tokens=tokens, steps=steps, full_eq_tokens=full_eq_tokens)
            write_report(args.output, report)
            soft = "" if wave_enabled else f"soft KL {rung['sink_kl_soft']:.6f} | "
            print(f"{soft}hard KL {rung['sink_kl_hard']:.6f}{sharpness}", flush=True)
            rung_tokens = next(next_eval, None)
        if tokens == args.total_tokens:
            status = "complete"
            break
        if args.soft_deadline_sec and time.monotonic() - start >= args.soft_deadline_sec:
            status = "soft_deadline"
            break

        step_start = time.monotonic()
        if args.pgd_lba_tau > 0 and tokens == prefix_end and "pgd_lba_event" not in report:
            event = amputate_latent_barriers(student, optimizer, tokens=tokens,
                                            tau=args.pgd_lba_tau, mode=args.pgd_lba_mode)
            report["pgd_lba_event"] = event
            print(json.dumps({"pgd_lba_event": event}), flush=True)
        if args.mode == "prog_dualscale":
            if layer_ends is None and not (wave_enabled or pgd_enabled):
                configure_progressive_phase(modules, args, steps, hard_start_step)
        elif not wave_enabled:
            phase_modules = modules
            if frontier is not None and args.mode == "squeeze_atanh":
                phase_modules = quantized_modules(student.model.layers[:entered_layers])
                vocab = [student.model.embed_tokens]
                if suffix_start is not None and suffix_start < num_layers:
                    phase_modules.extend(quantized_modules(student.model.layers[suffix_start:]))
                    vocab.append(student.lm_head)
                phase_modules.extend(quantized_modules(torch.nn.ModuleList(vocab)))
                if args.pgd_freeze_prior:
                    phase_modules = [module for module in phase_modules if module.phi.requires_grad]
            configure_phase(phase_modules, optimizer, args, tokens, step_tokens)
        count = min(step_tokens, rung_tokens - tokens)
        if prefix_stage is not None:
            count = min(count, (prefix_stage + 1) * args.pgd_stage_tokens - tokens)
        batches = training_step_batches(stream, args, tokens, count, steps, device)
        bop_update = bop if args.mode == "bop2" and (steps + 1) % args.bop_step_every == 0 else None
        configure_lr(optimizer, args, tokens, pgd_prefix_end=prefix_end if pgd_enabled else None)
        if log_hidden_cos:
            hidden_cos_weight = hidden_cos_schedule(args, tokens)
        for module in teacher_bwd_modules:
            module.teacher_bwd_lambda = current_lam
        aux_scale = wave_aux_scale(args, tokens, wave_finish_tokens) if wave_enabled else 1.0
        metrics = train_step(student, train_teacher, batches, optimizer, vocab_size=args.train_vocab_size,
                             chunk_positions=args.kl_chunk_positions, lambda_sq=args.lambda_sq,
                             lambda_bin=args.lambda_bin, norm_wd=args.norm_wd, bop_update=bop_update,
                             renorm_rho=args.renorm_rho,
                             hidden_cos_weight=hidden_cos_weight, hidden_cos_stride=args.hidden_cos_stride,
                             return_aux_metrics=log_hidden_cos,
                             spectral_probes=probes if tokens + count == rung_tokens else None,
                             wave_alphas=wave_alphas, wave_weights=tuple(weight * aux_scale for weight in wave_weights),
                             pgd_frontier_layer=frontier, pgd_attn_cos_weight=args.pgd_attn_cos_weight,
                             pgd_staggered_kl=args.pgd_staggered_kl, pgd_loss_type=args.pgd_loss_type,
                             pgd_bidir_suffix_start=suffix_start, pgd_bidir_noise_rel=args.pgd_bidir_noise_rel,
                             pgd_bidir_suffix_kl_weight=args.pgd_bidir_suffix_kl_weight,
                             phase2_attn_cos_weight=phase2_attn_schedule(args, tokens, prefix_end),
                             phase2_attn_layers=args.phase2_attn_layers,
                             teacher_temperature=args.teacher_temperature,
                             gird_gram_weight=gird_weight_schedule(args.gird_gram_weight, args, tokens),
                             gird_cka_weight=gird_weight_schedule(args.gird_cka_weight, args, tokens),
                             gird_layers=args.gird_layers, gird_subsample=args.gird_subsample,
                             reverse_kl_weight=args.reverse_kl_weight)
        if frontier is not None:
            kl, counts, pgd_metrics = metrics
            last_hidden_cos = None
        elif wave_enabled:
            kl, counts, hidden_cos, wave_metrics = metrics
            last_hidden_cos = float(hidden_cos) if hidden_cos is not None else None
        elif log_hidden_cos:
            kl, counts, hidden_cos = metrics
            last_hidden_cos = float(hidden_cos) if hidden_cos is not None else None
        else:
            kl, counts = metrics
        last_kl = float(kl) if kl is not None else None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if frontier is not None:
            direction, attention = pgd_metrics.tolist()
            if not (math.isfinite(direction) and math.isfinite(attention)):
                raise FloatingPointError(f"Non-finite PGD cosine loss at {tokens:,} tokens")
            if last_kl is not None and not math.isfinite(last_kl):
                raise FloatingPointError(f"Non-finite PGD suffix KL at {tokens:,} tokens")
        elif not math.isfinite(last_kl):
            raise FloatingPointError(f"Non-finite training KL at {tokens:,} tokens")
        flip_count, flip_back_count = counts.tolist()
        flips += flip_count
        flip_backs += flip_back_count
        tokens += count
        layer_tokens += count * active_layers
        full_eq_tokens = layer_tokens / num_layers
        steps += 1
        if wave_enabled:
            norm, cos, attn_cos = wave_metrics.tolist()
            report["step_history"].append(dict(
                step=steps, tokens=tokens, tokens_before_step=tokens - count, train_sink_kl=last_kl,
                wave_active_layers=sum(alpha > 0 for alpha in wave_alphas),
                wave_mean_alpha=sum(wave_alphas) / len(wave_alphas),
                wave_aux_scale=aux_scale,
                wave_norm_loss=norm, wave_cos_loss=cos, wave_attn_cos_loss=attn_cos,
            ))
        if args.bcs_every_tokens and tokens % args.bcs_every_tokens == 0:
            # Reuse this step's already-counted windows; the transfer windows
            # are outside the entire training prefix and never used for acceptance.
            ids = torch.cat(batches)
            fit = CalibrationKL(teacher, list(ids[::2].split(1)),
                                args.train_vocab_size, args.kl_chunk_positions)
            guard = CalibrationKL(teacher, list(ids[1::2].split(1)),
                                  args.train_vocab_size, args.kl_chunk_positions)
            for _ in range(args.bcs_sweeps):
                paths = sweep_paths(student, len(report["bcs_history"]), args.bcs_max_blocks)
                metrics = bcs_sweep(student, fit, guard, heldout, paths=paths,
                                    damp=args.bcs_damp, shortlist=args.bcs_shortlist,
                                    max_groups=args.bcs_max_groups, optimizer=optimizer)
                report["bcs_history"].append(dict(tokens=tokens, **metrics))
                print(json.dumps(report["bcs_history"][-1]), flush=True)
        segment_train_seconds += time.monotonic() - step_start
        if frontier is not None:
            report["pgd_history"].append(dict(
                step=steps, tokens=tokens, full_eq_tokens=full_eq_tokens,
                pgd_frontier_layer=frontier, pgd_active_layers=active_layers,
                pgd_dir_loss=direction, pgd_attn_loss=attention,
                train_seconds=prior_train_seconds + segment_train_seconds,
            ))
            if suffix_milestones is not None:
                report["pgd_history"][-1].update(pgd_bidir_suffix_start=suffix_start, pgd_bidir_suffix_kl=last_kl)
        if steps == 64:
            elapsed = prior_train_seconds + segment_train_seconds
            throughput = 3600 * tokens / elapsed if device.type == "cuda" and elapsed else None
            profile = dict(steps=steps, tokens=tokens, elapsed_train_sec=elapsed, tok_per_gpu_hr=throughput)
            if device.type == "cuda":
                profile.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
            report["step_64_profile"] = profile
            rate = f"{throughput:.0f}" if throughput is not None else "n/a"
            print(f"step 64 profile | elapsed_train_sec {elapsed:.3f} | tok_per_gpu_hr {rate}", flush=True)
        if steps % 10 == 0:
            metric = f"PGD direction {direction:.6f}" if frontier is not None else f"sink KL {last_kl:.6f}"
            print(f"step {steps} | tokens {tokens:,} | {metric}", flush=True)

    if args.save_checkpoint and checkpoint_tokens != tokens:
        checkpoint_current_state()
    train_seconds = prior_train_seconds + segment_train_seconds
    report.update(status=status, tokens=tokens, steps=steps, train_seconds=train_seconds,
                  full_eq_tokens=full_eq_tokens,
                  total_train_seconds=train_seconds, train_sink_kl=last_kl, flip_count=flips,
                  flip_back_count=flip_backs)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--eval-bonsai", action="store_true")
    action.add_argument("--mode", choices=MODES)
    parser.add_argument("--teacher", "--model-dir", type=Path, default=TEACHER)
    parser.add_argument("--bonsai-gguf", type=Path, default=BONSAI)
    parser.add_argument("--train-tokens", type=Path, default=POOL_DATA / "binary8b_balanced_v2/binary8b_train_tokens.bin")
    parser.add_argument("--eval-splits", type=Path, default=POOL_DATA / "binary8b_eval_splits.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-tokens", type=int, default=4_194_304)
    parser.add_argument("--eval-rungs", help="Comma-separated training token counts. Includes 0 and total tokens.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seq-lens", help="Comma-separated lengths cycled per optimizer step.")
    parser.add_argument("--step-tokens", type=int, help="Tokens per optimizer step (default 4096 for long contexts).")
    parser.add_argument("--eval-seq-len", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-seqs-per-domain", type=int, default=32)
    parser.add_argument("--kl-chunk-positions", type=int, default=128)
    parser.add_argument("--train-vocab-size", type=int, default=BONSAI_VOCAB_SIZE)
    parser.add_argument("--eval-vocab-size", type=int, default=BONSAI_VOCAB_SIZE)
    parser.add_argument("--quantize-vocab", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quarot", action="store_true", help="Rotate the Qwen3 residual stream before Q1_0 initialization.")
    parser.add_argument("--layer-wave", choices=("none", "top_down", "bottom_up"), default="none")
    parser.add_argument("--wave-align-teacher-quarot", action=argparse.BooleanOptionalAction, default=None,
                        help="Rotate the wave training teacher when using QuaRot (enabled by default).")
    parser.add_argument("--wave-finish-tokens", type=int, default=0,
                        help="Explicit wave end token count. Zero uses --wave-finish-frac.")
    parser.add_argument("--wave-finish-frac", type=float, default=0.5)
    parser.add_argument("--wave-window-frac", type=float, default=0.25)
    parser.add_argument("--wave-temp-schedule", choices=("exp_decoupled", "linear_alpha"), default="exp_decoupled",
                        help="Use token-based exponential sharpness or the v1 linear blend schedule.")
    parser.add_argument("--wave-aux-decay-frac", type=float, default=0.8,
                        help="Training fraction by which wave auxiliary weights reach zero. Zero disables decay.")
    parser.add_argument("--wave-norm-loss-weight", type=float, default=0.05)
    parser.add_argument("--wave-cos-weight", type=float, default=0.05)
    parser.add_argument("--wave-attn-cos-weight", type=float, default=0.05)
    parser.add_argument("--pgd-milestones", help="Comma-separated, increasing prefix frontier layer indices.")
    parser.add_argument("--pgd-bidir-suffix-milestones",
                        help="Comma-separated suffix start layers, one per prefix stage. Model depth skips the suffix.")
    parser.add_argument("--pgd-bidir-noise-rel", type=float, default=0.35,
                        help="Gaussian noise standard deviation relative to each teacher token's RMS.")
    parser.add_argument("--pgd-bidir-suffix-kl-weight", type=float, default=1.0,
                        help="Weight for mean sink-excluded suffix KL in the PGD prefix stages.")
    parser.add_argument("--pgd-stage-tokens", type=int, default=524_288)
    parser.add_argument("--pgd-attn-cos-weight", type=float, default=0.05)
    parser.add_argument("--pgd-loss-type", choices=("cosine", "mse", "norm_mse", "pre_norm_mse"), default="cosine")
    parser.add_argument("--pgd-freeze-prior", action="store_true",
                        help="Train only newly added layers after the first PGD prefix stage.")
    parser.add_argument("--pgd-freeze-mode", choices=("stage_end", "completed_sharp"), default="stage_end",
                        help="With progressive PGD and --pgd-freeze-prior, pause sharpening or finish it before freezing.")
    parser.add_argument("--pgd-layer-ramp-tokens", type=int, default=0,
                        help="Layer age for progressive sharpening. Zero uses the full-depth soft budget.")
    parser.add_argument("--pgd-layer-warmup-steps", type=int, default=0,
                        help="Warm up each PGD stage's learning rates upon entry.")
    parser.add_argument("--pgd-switch-warmup-steps", type=int, default=0,
                        help="Warm up all active learning rates after each PGD frontier switch.")
    parser.add_argument("--pgd-staggered-kl", action="store_true",
                        help="Use full-depth logit KL with PGD layer entry and sharpening.")
    parser.add_argument("--pgd-lba-tau", type=float, default=0.0,
                        help="Equalize dense body latent magnitudes at prefix-to-KL handoff when positive.")
    parser.add_argument("--pgd-lba-mode", choices=LBA_MODES, default="median")
    parser.add_argument("--phase2-attn-cos-weight", type=float, default=0.0,
                        help="Initial weight of the full-depth attention cosine loss.")
    parser.add_argument("--phase2-attn-layers", type=str, default="20,21,22,23,24,25,26",
                        help="Comma-separated decoder layers for the full-depth attention cosine loss.")
    parser.add_argument("--phase2-attn-decay", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--freeze-vocab-signs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--oracle-bonsai-signs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--oracle-bonsai-scales", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--init-gptq-q10", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--init-zasp-checkpoint", type=Path, help="Initialize from a packed ZASP Q1_0 checkpoint.")
    parser.add_argument("--init-zasp-skip-vocab", action="store_true", help="Keep the student's initial vocabulary weights.")
    parser.add_argument("--gptq-calib-seqs", type=int, default=64)
    parser.add_argument("--gptq-damp", type=float, default=0.05)
    parser.add_argument("--save-checkpoint", type=Path)
    parser.add_argument("--checkpoint-on-rung", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--init-scale-mult", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lowrank-ranks", help="Comma-separated, increasing body latent ranks for prog_dualscale.")
    parser.add_argument("--lowrank-stage-fracs", help="Token fractions at which the corresponding ranks activate.")
    parser.add_argument("--lowrank-lr", type=float, help="AdamW learning rate for low-rank factors (defaults to --lr).")
    parser.add_argument("--scale-lr", type=float, default=0.005)
    parser.add_argument("--norm-lr", type=float, default=0.001)
    parser.add_argument("--beta2", type=float, default=0.999, help="Second-moment decay for factored AdamW.")
    parser.add_argument("--lat-opt", choices=LAT_OPTIMIZERS, default="factored_adamw")
    parser.add_argument("--muon-rms-scale", type=float, default=1.0)
    parser.add_argument("--muon-depth-mult", type=float, default=1.0)
    parser.add_argument("--renorm-rho", type=float)
    parser.add_argument("--spectral-beta-nu", type=float, default=0.9)
    parser.add_argument("--spectral-noise-scale", type=float, default=1.0)
    parser.add_argument("--spectral-rms-match", choices=("adamw_online", "fixed"), default="adamw_online")
    parser.add_argument("--spectral-fixed-rms", type=float, default=0.015,
                        help="Fixed spectral update RMS at latent LR 0.015, scaled with the scheduled LR.")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine", "wsd"), default="constant")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--wsd-decay-frac", type=float, default=0.2,
                        help="Fraction of the training token budget used for WSD cosine decay.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--scale-wd", type=float, default=0.)
    parser.add_argument("--lat-wd", type=float, default=0.0)
    parser.add_argument("--norm-wd", type=float, default=1e-4)
    parser.add_argument("--lat-init-power", type=float, default=1.0)
    parser.add_argument("--lat-clip", type=float, default=1.5)
    parser.add_argument("--hard-margin-cap", type=float, default=0.0,
                        help="Cap dense hard STE latent magnitudes when positive.")
    parser.add_argument("--hard-margin-cap-mode", choices=HARD_MARGIN_CAP_MODES, default="relative",
                        help="Measure the cap in units of the STE analytical scale or in latent units.")
    parser.add_argument("--squeeze-bound", type=float, default=0.995)
    parser.add_argument("--squeeze-frac", type=float, default=0.25)
    parser.add_argument("--hard-frac", type=float, default=0.25)
    parser.add_argument("--lambda-sq", type=float, default=1.0)
    parser.add_argument("--lambda-bin", type=float, default=0.1)
    parser.add_argument("--hidden-cos-weight", type=float, default=0.0,
                        help="Initial weight for non-sink hidden cosine distillation.")
    parser.add_argument("--reverse-kl-weight", type=float, default=0.0)
    parser.add_argument("--fresh-resume", action="store_true")
    parser.add_argument("--gird-gram-weight", type=float, default=0.0)
    parser.add_argument("--gird-cka-weight", type=float, default=0.0)
    parser.add_argument("--gird-layers", default="2,4,6,8,10,12,14,16,18,20,22,24,26")
    parser.add_argument("--gird-subsample", type=int, default=128)
    parser.add_argument("--gird-decay", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--teacher-temperature", type=float, default=1.0)
    parser.add_argument("--hidden-cos-decay-frac", type=float, default=0.6,
                        help="Fraction of the training budget by which the weight decays to zero.")
    parser.add_argument("--hidden-cos-stride", type=int, default=4,
                        help="Sample every Nth decoder state and always include the final state.")
    parser.add_argument("--teacher-bwd-lambda", type=float, default=0.0)
    parser.add_argument("--teacher-bwd-renorm", action=argparse.BooleanOptionalAction, default=False,
                        help="Renormalize each mixed g128 backward transport group B_g to the student group RMS")
    parser.add_argument("--teacher-bwd-hold-frac", type=float, default=0.5)
    parser.add_argument("--teacher-bwd-zero-frac", type=float, default=0.75)
    parser.add_argument("--teacher-bwd-diag-batches", type=int, default=0,
                        help="Number of fixed C4 evaluation windows to probe at active intermediate rungs.")
    parser.add_argument("--t-start", type=float, default=1.)
    parser.add_argument("--t-end", type=float, default=0.1)
    parser.add_argument("--prog-t-start", type=float, default=0.2)
    parser.add_argument("--prog-t-end", type=float, default=20.0)
    parser.add_argument("--prog-normalizer", choices=PROG_NORMALIZERS, default="tanh")
    parser.add_argument("--rho-skip-qk", action="store_true")
    parser.add_argument("--rho-norm-min", type=float, default=DEFAULT_RHO_NORM_MIN)
    parser.add_argument("--layer-stagger-anneal", action="store_true",
                        help="End body annealing at 35%% to 85%% of the token budget by layer depth. Set on resume.")
    parser.add_argument("--noise-start", type=float, default=0.025)
    parser.add_argument("--anneal-grad-floor", type=float, default=0.0)
    parser.add_argument("--grad-floor-mode", choices=("absolute", "relative"), default="absolute",
                        help="Apply the progressive gradient floor after or before sharpness rescaling.")
    parser.add_argument("--freeze-hard-analytical-scale", action=argparse.BooleanOptionalAction, default=False,
                        help="Keep the pre-projection analytical scale throughout progressive hard polish.")
    parser.add_argument("--beta-x", type=float, default=0.95)
    parser.add_argument("--beta-g", type=float, default=0.9)
    parser.add_argument("--curv-coeff", type=float, default=1e-4)
    parser.add_argument("--bop-flip-rate", type=float, default=1e-4)
    parser.add_argument("--bop-min-tau", type=float, default=0.)
    parser.add_argument("--bop-step-every", type=int, default=1)
    parser.add_argument("--bcs-every-tokens", type=int, default=0)
    parser.add_argument("--bcs-sweeps", type=int, default=1)
    parser.add_argument("--bcs-max-blocks", type=int, default=16)
    parser.add_argument("--bcs-max-groups", type=int, default=4096)
    parser.add_argument("--bcs-shortlist", type=int, default=8)
    parser.add_argument("--bcs-damp", type=float, default=0.05)
    parser.add_argument("--bcs-heldout-tokens", type=int, default=4096)
    parser.add_argument("--soft-deadline-sec", type=float, default=3200., help="Wall-clock soft deadline. 0 disables it.")
    args = parser.parse_args(argv)
    if not 0.0 <= args.reverse_kl_weight <= 1.0:
        parser.error("--reverse-kl-weight must be between zero and one")
    if args.fresh_resume and not args.resume_from:
        parser.error("--fresh-resume requires --resume-from")
    try:
        args.gird_layers = tuple(int(layer) for layer in args.gird_layers.split(","))
    except ValueError:
        parser.error("--gird-layers must list integer layer indices")
    if (args.gird_subsample < 2 or len(set(args.gird_layers)) != len(args.gird_layers)
            or any(not 0 <= layer < 28 for layer in args.gird_layers)
            or any(not 0 <= weight < math.inf for weight in (args.gird_gram_weight, args.gird_cka_weight))):
        parser.error("Invalid GIRD layers, weights or subsample size")
    if not 0.0 <= args.wave_aux_decay_frac <= 1.0:
        parser.error("--wave-aux-decay-frac must be in [0, 1]")
    if args.wave_align_teacher_quarot is None:
        args.wave_align_teacher_quarot = args.quarot and args.layer_wave != "none"
    if args.layer_wave != "none":
        if args.eval_bonsai:
            parser.error("--layer-wave requires a Q1_0 training mode")
        if args.layer_stagger_anneal or args.bcs_every_tokens:
            parser.error("--layer-wave replaces --layer-stagger-anneal and is incompatible with BCS sweeps")
        if args.wave_finish_tokens < 0 or (not args.wave_finish_tokens and not 0 < args.wave_finish_frac <= 1):
            parser.error("Wave finish requires positive tokens or a fraction in (0, 1]")
        if not math.isfinite(args.wave_window_frac):
            parser.error("--wave-window-frac must be finite")
        if any(not 0 <= weight < math.inf for weight in (
            args.wave_norm_loss_weight, args.wave_cos_weight, args.wave_attn_cos_weight,
        )):
            parser.error("Wave loss weights must be finite and nonnegative")
    if not math.isfinite(args.hard_margin_cap):
        parser.error("--hard-margin-cap must be finite")
    if not math.isfinite(args.phase2_attn_cos_weight):
        parser.error("--phase2-attn-cos-weight must be finite")
    try:
        args.phase2_attn_layers = tuple(map(int, args.phase2_attn_layers.split(",")))
    except ValueError:
        parser.error("--phase2-attn-layers must be comma-separated integers")
    if min(args.phase2_attn_layers) < 0 or len(set(args.phase2_attn_layers)) != len(args.phase2_attn_layers):
        parser.error("--phase2-attn-layers must contain distinct nonnegative indices")
    if args.layer_stagger_anneal and args.mode != "prog_dualscale":
        parser.error("--layer-stagger-anneal requires --mode prog_dualscale")
    if args.layer_stagger_anneal and args.lowrank_ranks is not None:
        parser.error("--layer-stagger-anneal is incompatible with --lowrank-ranks")
    if args.layer_stagger_anneal and args.bcs_every_tokens > 0:
        parser.error("--layer-stagger-anneal is incompatible with BCS sweeps, which start in the hard phase")
    if args.lowrank_ranks is not None:
        if args.mode != "prog_dualscale":
            parser.error("--lowrank-ranks requires prog_dualscale")
        if (args.bcs_every_tokens or args.oracle_bonsai_signs
                or (not args.resume_from and (args.init_gptq_q10 or args.init_zasp_checkpoint))):
            parser.error("--lowrank-ranks requires the frozen initial latent and is incompatible with sign rewrites")
        if args.lat_opt in SPECTRAL_LAT_OPTIMIZERS:
            parser.error("--lat-opt muon and spectral_repro require dense body latents")
        try:
            args.lowrank_ranks = tuple(map(int, args.lowrank_ranks.split(",")))
        except ValueError:
            parser.error("--lowrank-ranks must be comma-separated integers")
        ranks = args.lowrank_ranks
        if ranks[0] < 1 or any(a >= b for a, b in zip(ranks, ranks[1:])):
            parser.error("--lowrank-ranks must be strictly increasing and positive")
        if args.lowrank_stage_fracs is None:
            args.lowrank_stage_fracs = {1: (0.0,), 3: (0.0, 0.35, 0.70)}.get(len(ranks))
        else:
            try:
                args.lowrank_stage_fracs = tuple(map(float, args.lowrank_stage_fracs.split(",")))
            except ValueError:
                parser.error("--lowrank-stage-fracs must be comma-separated floats")
        fracs = args.lowrank_stage_fracs
        if (fracs is None or len(fracs) != len(ranks) or fracs[0] != 0.0
                or any(not 0 <= f < 1 for f in fracs) or any(a >= b for a, b in zip(fracs, fracs[1:]))):
            parser.error("--lowrank-stage-fracs must match the ranks and increase from 0.0 within [0, 1)")
        if args.lowrank_lr is not None and not 0 <= args.lowrank_lr < math.inf:
            parser.error("--lowrank-lr must be finite and nonnegative")
    elif args.lowrank_stage_fracs is not None or args.lowrank_lr is not None:
        parser.error("--lowrank-stage-fracs and --lowrank-lr require --lowrank-ranks")
    try:
        args.seq_lens = tuple(map(int, args.seq_lens.split(","))) if args.seq_lens else (args.seq_len,)
    except ValueError:
        parser.error("--seq-lens must be comma-separated integers")
    args.seq_len = args.seq_lens[0]
    fixed_tokens = (args.step_tokens is not None or max(args.seq_lens) > 512 or
                    len(args.seq_lens) > 1 or args.bcs_every_tokens != 0)
    if args.step_tokens is None:
        args.step_tokens = 4096 if fixed_tokens else args.batch_size * args.grad_accum * args.seq_len
    if min(args.seq_lens) < 2 or args.step_tokens <= 0 or any(args.step_tokens % n for n in args.seq_lens):
        parser.error("Step tokens must be a positive multiple of every sequence length")
    if min(args.pgd_layer_warmup_steps, args.pgd_switch_warmup_steps) < 0:
        parser.error("PGD layer and switch warmup steps must be nonnegative")
    if args.pgd_staggered_kl and (args.pgd_milestones is None or args.mode != "prog_dualscale"):
        parser.error("--pgd-staggered-kl requires --pgd-milestones and --mode prog_dualscale")
    if args.pgd_freeze_prior and (args.pgd_milestones is None or args.pgd_staggered_kl):
        parser.error("--pgd-freeze-prior requires --pgd-milestones and is incompatible with --pgd-staggered-kl")
    if not math.isfinite(args.pgd_lba_tau):
        parser.error("--pgd-lba-tau must be finite")
    if args.pgd_lba_tau > 0 and (
        args.pgd_milestones is None or args.pgd_staggered_kl or args.mode != "prog_dualscale"
        or args.lowrank_ranks is not None
    ):
        parser.error("Positive --pgd-lba-tau requires prefix PGD with dense prog_dualscale latents")
    if args.pgd_milestones is not None:
        if args.eval_bonsai or args.layer_wave != "none" or args.layer_stagger_anneal or args.bcs_every_tokens > 0:
            parser.error("--pgd-milestones is incompatible with Bonsai evaluation, layer wave, layer staggering and BCS")
        try:
            milestones = tuple(map(int, args.pgd_milestones.split(",")))
        except ValueError:
            parser.error("--pgd-milestones must be comma-separated integers")
        if milestones[0] < 0 or any(a >= b for a, b in zip(milestones, milestones[1:])):
            parser.error("--pgd-milestones must be strictly increasing and nonnegative")
        if args.pgd_stage_tokens <= 0 or args.pgd_stage_tokens % args.step_tokens:
            parser.error("--pgd-stage-tokens must be a positive multiple of step tokens")
        if len(milestones) * args.pgd_stage_tokens >= args.total_tokens:
            parser.error("PGD prefix stages must leave tokens for full-depth training")
        if not 0 <= args.pgd_attn_cos_weight < math.inf or args.pgd_layer_ramp_tokens < 0:
            parser.error("PGD attention weight must be finite and nonnegative and the layer ramp must be nonnegative")
        args.pgd_milestones = milestones
    if args.pgd_bidir_suffix_milestones is not None:
        try:
            suffix_milestones = tuple(map(int, args.pgd_bidir_suffix_milestones.split(",")))
        except ValueError:
            parser.error("--pgd-bidir-suffix-milestones must be comma-separated integers")
        try:
            validate_pgd_suffix_milestones(args.pgd_milestones, suffix_milestones)
        except ValueError as error:
            parser.error(str(error))
        if args.pgd_staggered_kl or args.pgd_freeze_prior or args.pgd_loss_type != "cosine":
            parser.error("Bidirectional PGD requires co-adaptive cosine prefix PGD")
        args.pgd_bidir_suffix_milestones = suffix_milestones
    if not (0 <= args.pgd_bidir_noise_rel < math.inf and 0 <= args.pgd_bidir_suffix_kl_weight < math.inf):
        parser.error("Bidirectional PGD noise and KL weight must be finite and nonnegative")
    if args.bcs_every_tokens < 0 or min(args.bcs_sweeps, args.bcs_max_blocks, args.bcs_max_groups,
                                      args.bcs_shortlist, args.bcs_heldout_tokens) < 1 or not (
            math.isfinite(args.bcs_damp) and args.bcs_damp > 0):
        parser.error("Invalid BCS sweep configuration")
    if args.bcs_every_tokens:
        if args.mode not in ("hard_ste", "prog_dualscale") or not args.quantize_vocab or not args.freeze_vocab_signs:
            parser.error("BCS requires hard_ste or prog_dualscale with frozen quantized vocabulary signs")
        if (args.bcs_every_tokens % args.step_tokens or args.step_tokens < 2 * max(args.seq_lens)
                or args.bcs_heldout_tokens % args.seq_len):
            parser.error("BCS intervals must align to steps with at least two sequences and full heldout sequences")

    if args.quarot and (args.oracle_bonsai_signs or args.oracle_bonsai_scales):
        parser.error("--quarot is incompatible with --oracle-bonsai-signs and --oracle-bonsai-scales")
    if args.quarot and args.eval_bonsai:
        parser.error("--quarot requires a Q1_0 training mode")
    if args.quarot and args.init_zasp_checkpoint and not args.resume_from:
        parser.error("--quarot is incompatible with initialization from an unrotated --init-zasp-checkpoint")
    if args.init_zasp_checkpoint and args.init_gptq_q10 and not args.resume_from:
        raise ValueError("--init-zasp-checkpoint and --init-gptq-q10 are mutually exclusive")
    if min(args.batch_size, args.grad_accum, args.eval_batch_size, args.eval_seqs_per_domain,
           args.kl_chunk_positions, args.bop_step_every, args.eval_vocab_size, args.train_vocab_size) < 1:
        parser.error("Batch, accumulation, chunk, vocabulary and Bop2 step sizes must be positive")
    if args.seq_len < 2 or args.eval_seq_len < 2:
        parser.error("Sequence lengths must be at least two")
    if args.mode and args.eval_vocab_size > args.train_vocab_size:
        parser.error("Evaluation vocabulary must fit inside the training vocabulary")
    if not 0 <= args.squeeze_frac <= 1 or not 0 <= args.hard_frac <= 1:
        parser.error("Squeeze and hard fractions must be in [0, 1]")
    if args.mode != "prog_dualscale" and args.squeeze_frac + args.hard_frac > 1:
        parser.error("Squeeze and hard fractions must sum to at most one")
    if not 0 < args.t_end <= args.t_start or min(args.noise_start, args.soft_deadline_sec) < 0:
        parser.error("Annealing requires 0 < t-end <= t-start and nonnegative noise and deadline")
    if not all(math.isfinite(t) and t > 0 for t in (args.prog_t_start, args.prog_t_end)):
        parser.error("Progressive sharpness endpoints must be finite and positive")
    if not 0 < args.rho_norm_min <= 1e6:
        parser.error("--rho-norm-min must be in (0, 1e6]")
    if not 0 <= args.warmup_frac < 1 or not 0 <= args.min_lr_ratio <= 1:
        parser.error("Warmup fraction must be in [0, 1) and minimum LR ratio in [0, 1]")
    if not 0 <= args.wsd_decay_frac <= 1:
        parser.error("--wsd-decay-frac must be in [0, 1]")
    if args.lr_schedule == "wsd" and args.warmup_frac + args.wsd_decay_frac > 1:
        parser.error("--warmup-frac and --wsd-decay-frac must sum to at most one for WSD")
    if not 0 < args.beta2 < 1:
        parser.error("--beta2 must be in (0, 1)")
    if not all(0 < x < math.inf for x in (args.muon_rms_scale, args.muon_depth_mult)):
        parser.error("Muon RMS and depth multipliers must be finite and positive")
    if args.renorm_rho is not None:
        if args.mode != "hard_ste" or not 0 < args.renorm_rho < args.lat_clip:
            parser.error("--renorm-rho requires hard_ste with a positive target below --lat-clip")
    if args.lat_opt != "factored_adamw" and args.mode not in ("hard_ste", "squeeze_atanh", "prog_dualscale"):
        parser.error(f"--lat-opt {args.lat_opt} requires a mode with body latents")
    if not 0 <= args.spectral_beta_nu < 1:
        parser.error("--spectral-beta-nu must be in [0, 1)")
    if not 0 <= args.spectral_noise_scale < math.inf:
        parser.error("--spectral-noise-scale must be finite and nonnegative")
    if not 0 < args.spectral_fixed_rms < math.inf:
        parser.error("--spectral-fixed-rms must be finite and positive")
    if not math.isfinite(args.teacher_temperature) or args.teacher_temperature <= 0:
        parser.error("--teacher-temperature must be finite and positive")
    if not (math.isfinite(args.hidden_cos_weight) and args.hidden_cos_weight >= 0):
        parser.error("hidden-cos-weight must be finite and nonnegative")
    if not 0 < args.hidden_cos_decay_frac <= 1:
        parser.error("hidden-cos-decay-frac must be in (0, 1]")
    if args.hidden_cos_stride < 1:
        parser.error("hidden-cos-stride must be at least 1")
    if not 0.0 <= args.teacher_bwd_lambda <= 1.0:
        parser.error("--teacher-bwd-lambda must be in [0, 1]")
    if not 0.0 <= args.teacher_bwd_hold_frac <= 1.0:
        parser.error("--teacher-bwd-hold-frac must be in [0, 1]")
    if not args.teacher_bwd_hold_frac <= args.teacher_bwd_zero_frac <= 1.0:
        parser.error("--teacher-bwd-zero-frac must be in [teacher-bwd-hold-frac, 1]")
    if args.teacher_bwd_diag_batches < 0:
        parser.error("--teacher-bwd-diag-batches must be nonnegative")
    if not (math.isfinite(args.anneal_grad_floor) and args.anneal_grad_floor >= 0):
        parser.error("The anneal gradient floor must be finite and nonnegative")
    if not (math.isfinite(args.lat_init_power) and 0 < args.lat_init_power <= 1.0):
        parser.error("--lat-init-power must be finite and in (0, 1]")
    if not (math.isfinite(args.lat_wd) and args.lat_wd >= 0.0):
        parser.error("--lat-wd must be finite and nonnegative")
    if args.gptq_calib_seqs < 1 or not (math.isfinite(args.gptq_damp) and args.gptq_damp >= 0):
        parser.error("GPTQ requires a positive calibration sequence count and finite nonnegative damping")
    if args.mode:
        alignment = args.step_tokens if fixed_tokens else args.seq_len
        if args.total_tokens < 0 or args.total_tokens % alignment:
            parser.error("total-tokens must be a nonnegative multiple of seq-len")
        default_rungs = [count for count in (524_288, 1_048_576, 2_097_152)
                         if count < args.total_tokens and count % alignment == 0]
        try:
            rungs = default_rungs if args.eval_rungs is None else [int(piece) for piece in args.eval_rungs.split(",")]
        except ValueError:
            parser.error("eval-rungs must be a comma-separated list of integers")
        if any(not 0 <= count <= args.total_tokens or count % alignment for count in rungs):
            parser.error("Eval rungs must be within the token budget and align to full sequences")
        args.eval_rungs = sorted({0, args.total_tokens, *rungs})
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    start = time.monotonic()
    windows = read_eval_windows(args.eval_splits, seq_len=args.eval_seq_len, per_domain=args.eval_seqs_per_domain,
                                vocab_size=args.eval_vocab_size)
    report = dict(config={name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
                  eval_tokens=sum(ids.numel() for ids in windows.values()),
                  eval_nonsink_tokens=sum(ids.numel() - len(ids) for ids in windows.values()))
    teacher = Qwen3ForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, local_files_only=True)
    teacher.eval().requires_grad_(False)
    teacher.config.use_cache = False
    if args.eval_vocab_size > teacher.config.vocab_size:
        raise ValueError("The evaluation vocabulary exceeds the teacher vocabulary")
    if args.eval_bonsai:
        run_bonsai(args, teacher, windows, device, report)
        report["status"] = "complete"
    else:
        run_training(args, teacher, windows, device, report, start)
    report["elapsed_sec"] = time.monotonic() - start
    write_report(args.output, report)


if __name__ == "__main__":
    main()
