#!/usr/bin/env python3
"""Inspect and load group-128 Q1_0 QuaRot weights into a dense Qwen3 model."""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM


FORMAT = "qwen3_q10_quarot_v1"
GROUP_SIZE = 128
DEFAULT_CONFIG = "Qwen/Qwen3-1.7B"
_VOCAB = "model.embed_tokens"
_PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
_NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Apply the normalized Walsh-Hadamard transform along the last dimension."""
    if x.ndim == 0 or not x.is_floating_point():
        raise ValueError("FWHT requires a floating-point tensor with at least one dimension")
    width = x.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError("Hadamard width must be a positive power of two")
    dtype = x.dtype
    if dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    for stage in range(width.bit_length() - 1):
        stride = 1 << stage
        pairs = x.unflatten(-1, (width // (2 * stride), 2, stride))
        even, odd = pairs.unbind(-2)
        x = torch.stack((even + odd, even - odd), dim=-2).flatten(-3)
    return (x * width**-0.5).to(dtype)


class RotatedFinalRMSNorm(nn.Module):
    """Apply the final RMSNorm in the original residual basis."""

    def __init__(self, norm: nn.Module, rotate_output: bool = True):
        super().__init__()
        self.norm = norm
        self.rotate_output = rotate_output
        self.training = norm.training

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(fwht(x))
        return fwht(out) if self.rotate_output else out


class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight.to(dtype) * x.to(dtype)


class _RotatedEmbedding(nn.Embedding):
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = super().forward(ids)
        return fwht(out.float()).to(out.dtype)


def unpack_q10_weight(
    packed_signs: torch.Tensor, scales_fp16: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Expand LSB-first signs and FP16 scales using a bounded row workspace."""
    if packed_signs.dtype != torch.uint8 or scales_fp16.dtype != torch.float16:
        raise ValueError("Q1_0 signs must be uint8 and scales must be float16")
    if scales_fp16.ndim != 2 or min(scales_fp16.shape) < 1:
        raise ValueError("Q1_0 scales must be a nonempty matrix")
    out_features, groups = scales_fp16.shape
    in_features = groups * GROUP_SIZE
    if packed_signs.shape != (out_features, in_features // 8):
        raise ValueError("Packed Q1_0 signs and scales have incompatible shapes")
    if packed_signs.device != scales_fp16.device or not dtype.is_floating_point:
        raise ValueError("Signs and scales must share a device and the output dtype must be floating point")

    weight = torch.empty((out_features, in_features), dtype=dtype, device=packed_signs.device)
    shifts = torch.arange(8, dtype=torch.uint8, device=packed_signs.device)
    rows_per_chunk = max(1, (1 << 20) // in_features)
    for start in range(0, out_features, rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        bits = (packed_signs[rows].unsqueeze(-1) >> shifts).bitwise_and_(1)
        signs = bits.to(torch.int8).mul_(2).sub_(1).reshape(-1, groups, GROUP_SIZE)
        block = signs * scales_fp16[rows].float().unsqueeze(-1)
        weight[rows] = block.flatten(1).to(dtype)
    return weight


def _module_paths(num_layers: int) -> tuple[list[str], list[str]]:
    body = [f"model.layers.{i}.{name}" for i in range(num_layers) for name in _PROJECTIONS]
    norms = [f"model.layers.{i}.{name}" for i in range(num_layers) for name in _NORMS]
    return [*body, _VOCAB], [*norms, "model.norm"]


def _inspect_header(archive) -> dict:
    meta = archive.metadata() or {}
    required = {"format": FORMAT, "group_size": str(GROUP_SIZE), "quarot_r1": "true", "tied_vocab": "true"}
    for key, value in required.items():
        if meta.get(key) != value:
            raise ValueError(f"Expected Q1_0 metadata {key}={value!r}")
    if not meta.get("base_model") or meta.get("unrotated_vocab") not in ("true", "false"):
        raise ValueError("Q1_0 metadata requires base_model and a boolean unrotated_vocab")
    vocab_size = int(meta.get("vocab_size", "0"))
    if vocab_size < 1:
        raise ValueError("Q1_0 metadata requires a positive vocab_size")

    keys = set(archive.keys())
    num_layers = sum(key.endswith(".input_layernorm.weight") for key in keys)
    matrices, norms = _module_paths(num_layers)
    census = dict(body_signs_bytes=0, body_scales_bytes=0, vocab_bytes=0, norm_bytes=0)
    expected = set()

    def shape(key, dtype, size, rank, bucket):
        expected.add(key)
        if key not in keys:
            raise ValueError(f"Missing Q1_0 tensor {key}")
        entry = archive.get_slice(key)
        dims = entry.get_shape()
        if entry.get_dtype() != dtype or len(dims) != rank or min(dims) < 1:
            raise ValueError(f"Invalid dtype or shape for Q1_0 tensor {key}")
        census[bucket] += prod(dims) * size
        return tuple(dims)

    for name in matrices:
        vocab = name == _VOCAB
        rows, groups = shape(f"{name}.q10_scales", "F16", 2, 2, "vocab_bytes" if vocab else "body_scales_bytes")
        signs = shape(f"{name}.q10_signs", "U8", 1, 2, "vocab_bytes" if vocab else "body_signs_bytes")
        if signs != (rows, groups * (GROUP_SIZE // 8)) or (vocab and rows != vocab_size):
            raise ValueError(f"Incompatible Q1_0 matrix shapes for {name}")
    for name in norms:
        shape(f"{name}.weight", "F32", 4, 1, "norm_bytes")
    if extra := keys.difference(expected):
        raise ValueError(f"Unexpected Q1_0 tensors: {', '.join(sorted(extra))}")
    total = sum(census.values())
    if int(meta.get("exact_payload_bytes", "-1")) != total:
        raise ValueError(f"Q1_0 exact_payload_bytes does not match the header census ({total} bytes)")
    return dict(**census, total_payload_bytes=total, metadata=meta)


def inspect_q10_safetensors(path: Path) -> dict:
    """Read the safetensors header and count payload bytes without loading tensors."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        census = _inspect_header(archive)
    return dict(**census, file_size_bytes=path.stat().st_size)


def load_q10_qwen3(
    safetensors_path: Path, config_source: str | Path = DEFAULT_CONFIG, *,
    dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> Qwen3ForCausalLM:
    """Materialize the packed weights as a tied, dense Qwen3 inference model."""
    target = torch.device(device)
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as archive:
        meta = _inspect_header(archive)["metadata"]
        config = Qwen3Config.from_pretrained(config_source, local_files_only=local_files_only)
        config.dtype = dtype
        config.vocab_size = int(meta["vocab_size"])
        config.tie_word_embeddings = True
        unrotated_vocab = meta["unrotated_vocab"] == "true"
        with torch.device("meta"):
            model = Qwen3ForCausalLM(config)
            if unrotated_vocab:
                embed = model.model.embed_tokens
                model.model.embed_tokens = _RotatedEmbedding(embed.num_embeddings, embed.embedding_dim, embed.padding_idx)

        matrices, norms = _module_paths(config.num_hidden_layers)
        expected_keys = {f"{name}.{suffix}" for name in matrices for suffix in ("q10_signs", "q10_scales")}
        expected_keys.update(f"{name}.weight" for name in norms)
        if set(archive.keys()) != expected_keys:
            raise ValueError("Q1_0 tensor names do not match the configuration's decoder layers")
        for name in matrices:
            module = model.get_submodule(name)
            if getattr(module, "bias", None) is not None:
                raise ValueError(f"Q1_0 requires a bias-free projection at {name}")
            rows, width = module.weight.shape
            signs_name = f"{name}.q10_signs"
            if tuple(archive.get_slice(signs_name).get_shape()) != (rows, width // 8) or width % GROUP_SIZE:
                raise ValueError(f"Q1_0 tensor shapes do not match the configuration for {name}")
            weight = unpack_q10_weight(archive.get_tensor(signs_name), archive.get_tensor(f"{name}.q10_scales"), dtype=dtype)
            module.weight = nn.Parameter(weight.to(target), requires_grad=False)

        for name in norms:
            norm = model.get_submodule(name)
            weight = archive.get_tensor(f"{name}.weight")
            if weight.shape != norm.weight.shape:
                raise ValueError(f"Q1_0 tensor shape does not match the configuration for {name}")
            # Copy even on CPU so the model owns the small FP32 norm tensors.
            model.set_submodule(name, _RMSNorm(weight.to(target, copy=True), norm.variance_epsilon))

    model.lm_head.weight = model.model.embed_tokens.weight
    assert model.lm_head.weight is model.model.embed_tokens.weight
    model.model.norm = RotatedFinalRMSNorm(model.model.norm, rotate_output=not unrotated_vocab)
    with torch.device("cpu"):
        rotary = type(model.model.rotary_emb)(model.config)
    model.model.rotary_emb = rotary.to(target)
    return model.eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args(argv)
    if args.inspect_only:
        result = inspect_q10_safetensors(args.model)
    else:
        model = load_q10_qwen3(args.model, args.config)
        result = dict(model=str(args.model), loaded=True, vocab_size=model.config.vocab_size)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
