#!/usr/bin/env python3
"""Export a QuaRot Qwen3 checkpoint as exact group-128 Q1_0 safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from huggingface_hub.utils import validate_repo_id
from safetensors import safe_open
from safetensors.torch import save_file

from load_q10_safetensors import (
    DEFAULT_CONFIG, FORMAT, GROUP_SIZE, inspect_q10_safetensors, load_q10_qwen3, unpack_q10_weight,
)
from make_tier0_rtn_seed import load_lab_stack


BONSAI_PAYLOAD_BYTES = 242_357_152
VOCAB_PATH = "model.embed_tokens"


def _pack_matrix(module):
    scales = module.scales().half().contiguous()
    signs = torch.empty((module.out_features, module.in_features // 8), dtype=torch.uint8, device=scales.device)
    shifts = torch.arange(8, dtype=torch.uint8, device=scales.device)
    for rows, source in module._source_chunks():
        positive = source > 0 if module.mode in ("ctrl_zeroflip", "bop2") else source >= 0
        bits = positive.reshape(source.shape[0], -1, 8).to(torch.uint8)
        signs[rows] = (bits << shifts).sum(-1, dtype=torch.uint8)
    return signs, scales


def _norm_at(student, name):
    module = student.get_submodule(name)
    return module.norm if name == "model.norm" else module


def _check_census(actual, expected):
    for name, size in expected.items():
        key = "total_payload_bytes" if name == "total_bytes" else name
        if actual[key] != size:
            raise RuntimeError(f"Expected {size:,} bytes for {key}, got {actual[key]:,}")


def _verify_parity(student, lab, artifact, config_source, matrix_paths, norm_paths):
    dtype = student.model.embed_tokens.compute_dtype
    generator = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.randint(student.config.vocab_size, (2, 32), generator=generator, device="cpu")
    expected_logits = student(input_ids=ids, use_cache=False).logits.float()
    restored = load_q10_qwen3(artifact, config_source, dtype=dtype, local_files_only=True)

    max_weight_diff = 0.0
    with safe_open(artifact, framework="pt", device="cpu") as archive:
        for name in matrix_paths:
            weight = restored.get_submodule(name).weight
            expected = student.get_submodule(name).effective_weight(dtype=torch.float32)
            packed = archive.get_tensor(f"{name}.q10_signs")
            scales = archive.get_tensor(f"{name}.q10_scales")
            for rows in lab._row_slices(weight.shape):
                exact = unpack_q10_weight(packed[rows], scales[rows], dtype=torch.float32)
                diff = (exact - expected[rows]).abs_().amax().item()
                if diff != 0.0:
                    raise RuntimeError(f"Packed weight parity failed at {name} (max absolute difference {diff})")
                if not torch.equal(weight[rows], exact.to(dtype)):
                    raise RuntimeError(f"Loaded weights differ from the packed weights at {name}")
                max_weight_diff = max(max_weight_diff, diff)
            del expected
    for name in norm_paths:
        weight = _norm_at(restored, name).weight
        expected = _norm_at(student, name).weight()
        diff = (weight - expected).abs_().amax().item()
        if diff != 0.0:
            raise RuntimeError(f"RMSNorm parity failed at {name} (max absolute difference {diff})")
        max_weight_diff = max(max_weight_diff, diff)

    logits = restored(input_ids=ids, use_cache=False).logits.float()
    max_logit_diff = (logits - expected_logits).abs_().amax().item()
    if not math.isfinite(max_logit_diff) or max_logit_diff > 1e-4:
        raise RuntimeError(f"Logit parity failed (max absolute difference {max_logit_diff})")
    return max_weight_diff, max_logit_diff


@torch.no_grad()
def export_checkpoint(
    checkpoint: Path, teacher: Path, output: Path, *,
    base_model_id: str = DEFAULT_CONFIG, verify_parity: bool = True,
) -> dict:
    """Export and validate a checkpoint before atomically publishing it to output."""
    validate_repo_id(base_model_id)
    if Path(base_model_id).exists():
        raise ValueError("--base-model-id must be a public Hugging Face repo ID")
    lab, _, _, baseline = load_lab_stack()
    student, ancestry = baseline.restore_checkpoint_student(checkpoint, teacher, hard_eval=True)
    if not ancestry["quarot"] or not ancestry["quantize_vocab"] or student.model.embed_tokens is not student.lm_head:
        raise ValueError("Export requires a QuaRot student with one quantized tied vocabulary")
    student.eval()
    for module in lab.quantized_modules(student):
        module.hard_eval = True

    expected_census = lab.q10_byte_census(student)
    total = expected_census["total_bytes"]
    config = student.config
    if (config.num_hidden_layers, config.hidden_size, config.vocab_size) == (28, 2048, 151_669):
        if total != BONSAI_PAYLOAD_BYTES:
            raise RuntimeError(f"Expected the {BONSAI_PAYLOAD_BYTES:,}-byte Qwen3-1.7B payload, got {total:,}")
    metadata = dict(
        format=FORMAT, base_model=base_model_id, group_size=str(GROUP_SIZE), vocab_size=str(config.vocab_size),
        quarot_r1="true", unrotated_vocab=str(ancestry["unrotated_vocab"]).lower(), tied_vocab="true",
        exact_payload_bytes=str(total),
    )

    matrix_paths = [*lab.body_paths(student), VOCAB_PATH]
    norm_paths = list(lab.norm_paths(student))
    tensors = {}
    for name in matrix_paths:
        signs, scales = _pack_matrix(student.get_submodule(name))
        tensors[f"{name}.q10_signs"] = signs
        tensors[f"{name}.q10_scales"] = scales
    for name in norm_paths:
        tensors[f"{name}.weight"] = _norm_at(student, name).weight().float().contiguous()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        save_file(tensors, temporary, metadata=metadata)
        del tensors
        census = inspect_q10_safetensors(temporary)
        _check_census(census, expected_census)
        weight_diff, logit_diff = None, None
        if verify_parity:
            weight_diff, logit_diff = _verify_parity(student, lab, temporary, teacher, matrix_paths, norm_paths)
        digest = hashlib.sha256()
        with temporary.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    byte_census = {key: value for key, value in census.items() if key not in ("file_size_bytes", "metadata")}
    return dict(
        output=str(output), file_size_bytes=census["file_size_bytes"], sha256=digest.hexdigest(),
        byte_census=byte_census, max_abs_weight_diff=weight_diff, max_abs_logit_diff=logit_diff, metadata=metadata,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, help="Local Qwen3 configuration directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model-id", default=DEFAULT_CONFIG)
    parser.add_argument("--verify-parity", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    receipt = export_checkpoint(
        args.checkpoint, args.teacher, args.output, base_model_id=args.base_model_id, verify_parity=args.verify_parity,
    )
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
