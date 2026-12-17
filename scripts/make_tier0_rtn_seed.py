#!/usr/bin/env python3
"""Save a zero-token QuaRot-R1 teacher-RTN checkpoint for Wave 5 fresh resume."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import torch


def load_lab_stack():
    """Load the bundled lab and baseline modules."""
    from src import binary17b_lab, gguf_q10, quarot_q10
    import run_wave23_gird

    return binary17b_lab, gguf_q10, quarot_q10, run_wave23_gird


@torch.no_grad()
def make_seed(args):
    lab, _, quarot, baseline = load_lab_stack()
    teacher = baseline.Qwen3ForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True,
    ).cpu().eval()
    student = quarot.prepare_quarot_student(
        teacher, mode="hard_ste", vocab_size=args.vocab_size, quantize_vocab=True,
        freeze_vocab_signs=True, lat_clip=args.lat_clip,
    )
    for module in lab.quantized_modules(student):
        module.lat_clip = args.lat_clip
        if module.phase != "hard":
            raise RuntimeError(f"Expected a hard-phase seed, got {module.mode}/{module.phase}")

    census = lab.q10_byte_census(student)
    if (args.vocab_size == 151_669 and teacher.config.num_hidden_layers == 28
            and teacher.config.hidden_size == 2048 and census["total_bytes"] != 242_357_152):
        raise RuntimeError(f"Expected the 242,357,152-byte Bonsai payload, got {census}")

    baseline.save_checkpoint(args.output, student, tokens=0, steps=0, optimizer=None)
    del student

    expected = dict(
        mode="hard_ste", quarot=True, quantize_vocab=True, freeze_vocab_signs=True,
        unrotated_vocab=False, tokens=0, steps=0, checkpoint_vocab_size=args.vocab_size,
    )
    ancestry = expected
    unrotate_dryrun_ok = None
    if args.verify_roundtrip:
        restored, ancestry = baseline.restore_checkpoint_student(
            args.output, args.teacher, freeze_vocab_signs=True,
        )
        for key, value in expected.items():
            if type(ancestry[key]) is not type(value) or ancestry[key] != value:
                raise RuntimeError(f"Unexpected seed ancestry for {key}: {ancestry[key]!r}")
        if lab.q10_byte_census(restored) != census:
            raise RuntimeError("Restoring the seed changed its Q1_0 payload census")
        quarot.convert_tied_vocab_to_unrotated_teacher(
            restored, teacher, lab=lab, init_scale_mult=1.0, lat_clip=args.lat_clip,
        )
        if (restored.model.norm.rotate_output or not restored.lm_head._fwht_embed_output
                or lab.q10_byte_census(restored) != census):
            raise RuntimeError("Unrotated tied-vocabulary dry run failed layout or payload parity")
        unrotate_dryrun_ok = True

    return dict(output=str(args.output), size_bytes=args.output.stat().st_size,
                q10_payload_bytes=census["total_bytes"], tokens=0, ancestry=ancestry,
                unrotate_dryrun_ok=unrotate_dryrun_ok)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=151_669)
    parser.add_argument("--lat-clip", type=float, default=4.0)
    parser.add_argument("--verify-roundtrip", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.vocab_size < 1 or not (math.isfinite(args.lat_clip) and args.lat_clip > 0):
        parser.error("--vocab-size and --lat-clip must be positive and finite")
    print(json.dumps(make_seed(args), allow_nan=False))


if __name__ == "__main__":
    main()
