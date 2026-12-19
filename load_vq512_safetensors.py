#!/usr/bin/env python3
"""Inspect and load row-scaled 8D VQ Qwen3 weights from safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import prod, sqrt
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM


DEFAULT_CONFIG = "Qwen/Qwen3-1.7B"
_VOCAB = "model.embed_tokens"
_PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
_LAYER_NORMS = (
    "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
)
_DTYPE_BYTES = {"U8": 1, "F16": 2, "F32": 4}


def fwht(value: torch.Tensor) -> torch.Tensor:
    """Apply the normalized Walsh-Hadamard transform to the last dimension."""
    if value.ndim == 0 or not value.is_floating_point():
        raise ValueError("FWHT requires a floating-point tensor with at least one dimension")
    width = value.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError("Hadamard width must be a positive power of two")
    result = value if value.dtype in (torch.float32, torch.float64) else value.float()
    stride = 1
    while stride < width:
        pairs = result.unflatten(-1, (width // (2 * stride), 2, stride))
        even, odd = pairs.unbind(-2)
        result = torch.stack((even + odd, even - odd), dim=-2).flatten(-3)
        stride *= 2
    return result / sqrt(width)


class RotatedFinalRMSNorm(nn.Module):
    """Apply the final RMSNorm with the two runtime basis transforms."""

    def __init__(self, norm: nn.Module, *, rotate_output: bool = True):
        super().__init__()
        self.norm = norm
        self.rotate_output = rotate_output
        self.training = norm.training

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(fwht(value).to(value.dtype))
        return fwht(normalized).to(normalized.dtype) if self.rotate_output else normalized


class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        value = hidden_states.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight.to(dtype) * value.to(dtype)


def _unpack_9bit_range(packed: torch.Tensor, start: int, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.uint16, device=packed.device)
    offsets = torch.arange(start, start + count, dtype=torch.int64, device=packed.device) * 9
    byte_offsets = offsets // 8
    shifts = offsets % 8
    values = (packed[byte_offsets] >> shifts) | (packed[byte_offsets + 1] << (8 - shifts))
    return (values & 511).to(torch.uint16)


def unpack_9bit_indices(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack little-endian, least-significant-bit-first nine-bit indices."""
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("Nine-bit indices must be stored as a uint8 tensor")
    if count < 0:
        raise ValueError("Index count must be nonnegative")
    flat = packed.detach().reshape(-1).to(torch.int64)
    expected = (count * 9 + 7) // 8
    if flat.numel() != expected:
        raise ValueError(f"Nine-bit payload has {flat.numel()} bytes, expected {expected}")
    return _unpack_9bit_range(flat, 0, count)


def unpack_vq512_matrix(
    indices_u8: torch.Tensor,
    codebook_fp16: torch.Tensor,
    scales_fp16: torch.Tensor,
    rows: int,
    cols: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode a row-scaled 512-entry VQ matrix with bounded row workspaces."""
    if rows < 1 or cols < 1 or cols % 8:
        raise ValueError("VQ matrix dimensions must be positive and the width divisible by eight")
    if indices_u8.dtype != torch.uint8 or indices_u8.ndim != 1:
        raise ValueError("Packed VQ512 indices must be a one-dimensional uint8 tensor")
    if codebook_fp16.dtype != torch.float16 or tuple(codebook_fp16.shape) != (512, 8):
        raise ValueError("VQ512 codebook must have shape [512, 8] and dtype float16")
    if scales_fp16.dtype != torch.float16 or tuple(scales_fp16.shape) != (rows,):
        raise ValueError("VQ512 row scales must be a float16 vector with one value per row")
    if not dtype.is_floating_point:
        raise ValueError("Output dtype must be floating point")
    if len({indices_u8.device, codebook_fp16.device, scales_fp16.device}) != 1:
        raise ValueError("Packed indices, codebook, and scales must share a device")

    index_count = rows * (cols // 8)
    expected_bytes = (index_count * 9 + 7) // 8
    if indices_u8.numel() != expected_bytes:
        raise ValueError(f"VQ512 payload has {indices_u8.numel()} bytes, expected {expected_bytes}")

    output = torch.empty((rows, cols), dtype=dtype, device=indices_u8.device)
    blocks_per_row = cols // 8
    rows_per_chunk = max(1, (1 << 18) // cols)
    packed = indices_u8.detach().reshape(-1).to(torch.int64)
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(rows, row_start + rows_per_chunk)
        first_index = row_start * blocks_per_row
        chunk_count = (row_end - row_start) * blocks_per_row
        indices = _unpack_9bit_range(packed, first_index, chunk_count).long()
        vectors = codebook_fp16[indices].float().reshape(row_end - row_start, cols)
        scales = scales_fp16[row_start:row_end].float().reshape(-1, 1)
        output[row_start:row_end] = (vectors * scales).to(dtype)
    return output


def _unpack_1bit_membership(packed: torch.Tensor, count: int) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise ValueError("Vocabulary membership must be a one-dimensional uint8 tensor")
    if packed.numel() != (count + 7) // 8:
        raise ValueError("Vocabulary membership payload has an invalid byte count")
    offsets = torch.arange(count, dtype=torch.int64, device=packed.device)
    values = packed.to(torch.int64)
    return ((values[offsets // 8] >> (offsets % 8)) & 1).bool()


def _unpack_vq256_matrix(
    indices_u8: torch.Tensor,
    codebook_fp16: torch.Tensor,
    scales_fp16: torch.Tensor,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if indices_u8.dtype != torch.uint8 or indices_u8.ndim != 1:
        raise ValueError("VQ256 indices must be a one-dimensional uint8 tensor")
    if rows < 1 or cols < 1 or cols % 8:
        raise ValueError("VQ256 matrix dimensions must be positive and the width divisible by eight")
    if codebook_fp16.dtype != torch.float16 or tuple(codebook_fp16.shape) != (256, 8):
        raise ValueError("VQ256 codebook must have shape [256, 8] and dtype float16")
    if scales_fp16.dtype != torch.float16 or tuple(scales_fp16.shape) != (rows,):
        raise ValueError("VQ256 row scales must be a float16 vector with one value per row")
    if indices_u8.numel() != rows * (cols // 8):
        raise ValueError("VQ256 payload has an invalid byte count")
    if len({indices_u8.device, codebook_fp16.device, scales_fp16.device}) != 1:
        raise ValueError("Packed indices, codebook, and scales must share a device")
    output = torch.empty((rows, cols), dtype=dtype, device=indices_u8.device)
    blocks_per_row = cols // 8
    rows_per_chunk = max(1, (1 << 18) // cols)
    packed = indices_u8.detach().reshape(-1)
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(rows, row_start + rows_per_chunk)
        first = row_start * blocks_per_row
        last = row_end * blocks_per_row
        indices = packed[first:last].long()
        vectors = codebook_fp16[indices].float().reshape(row_end - row_start, cols)
        scales = scales_fp16[row_start:row_end].float().reshape(-1, 1)
        output[row_start:row_end] = (vectors * scales).to(dtype)
    return output


def unpack_tiered_vocab(
    archive: Any,
    meta: dict[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reconstruct vocabulary rows from membership-selected 512/256 codebooks."""
    vocab_size = _positive_int(meta, "vocab_size")
    hidden_size = _positive_int(meta, "hidden_size")
    if not dtype.is_floating_point:
        raise ValueError("Output dtype must be floating point")
    k512_rows = meta.get("vocab_k512_rows", 0)
    if not isinstance(k512_rows, int) or isinstance(k512_rows, bool) or not 0 <= k512_rows <= vocab_size:
        raise ValueError("Invalid vocab_k512_rows metadata")
    if k512_rows and k512_rows % 8:
        raise ValueError("vocab_k512_rows must be divisible by eight")

    if k512_rows:
        membership = _unpack_1bit_membership(
            _get_tensor(archive, "vocab.membership"), vocab_size,
        )
        if int(membership.sum().item()) != k512_rows:
            raise ValueError("Vocabulary membership count disagrees with metadata")
        group_rows = {512: torch.where(membership)[0], 256: torch.where(~membership)[0]}
    else:
        group_rows = {None: torch.arange(vocab_size)}

    output = torch.empty((vocab_size, hidden_size), dtype=dtype)
    covered = torch.zeros(vocab_size, dtype=torch.bool)
    codebooks: dict[str, torch.Tensor] = {}
    entries = meta.get("matrix_manifest")
    if not isinstance(entries, list):
        raise ValueError("Vocabulary metadata requires a matrix_manifest list")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid vocabulary matrix manifest entry")
        if entry.get("path") != _VOCAB:
            continue
        start, end = entry.get("row_start"), entry.get("row_end")
        group = entry.get("vocab_group")
        if (not isinstance(start, int) or isinstance(start, bool)
                or not isinstance(end, int) or isinstance(end, bool) or not 0 <= start < end):
            raise ValueError("Invalid vocabulary row range in matrix manifest")
        if group not in (None, 256, 512) or group not in group_rows or end > len(group_rows[group]):
            raise ValueError("Vocabulary matrix group or row range is invalid")
        destinations = group_rows[group][start:end]
        if bool(covered[destinations].any()):
            raise ValueError("Vocabulary matrix manifest contains overlapping rows")

        rows, cols = entry.get("shape", (None, None))
        if rows != end - start or cols != hidden_size:
            raise ValueError("Vocabulary matrix shape disagrees with its manifest range")
        codebook_key = entry.get("codebook_key")
        if not isinstance(codebook_key, str):
            raise ValueError("Vocabulary matrix has no codebook key")
        if codebook_key not in codebooks:
            codebooks[codebook_key] = _get_tensor(archive, codebook_key)
        codebook = codebooks[codebook_key]
        scales = _get_tensor(archive, entry["scales_key"])
        indices = _get_tensor(archive, entry["indices_key"])
        if entry.get("kind") == "vq512":
            dense = unpack_vq512_matrix(indices, codebook, scales, rows, cols, dtype=dtype)
        elif entry.get("kind") == "vq256":
            dense = _unpack_vq256_matrix(indices, codebook, scales, rows, cols, dtype)
        else:
            raise ValueError("Unsupported vocabulary matrix encoding")
        output.index_copy_(0, destinations, dense)
        covered[destinations] = True

    if not bool(covered.all()):
        raise ValueError("Vocabulary matrix manifest does not cover every row")
    return output


def _positive_int(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"Metadata requires a positive integer {key}")
    return value


def _get_tensor(archive: Any, key: str) -> torch.Tensor:
    getter = getattr(archive, "get_tensor", None)
    return getter(key) if getter is not None else archive[key]


def _body_paths(num_layers: int) -> set[str]:
    return {
        f"model.layers.{index}.{projection}"
        for index in range(num_layers)
        for projection in _PROJECTIONS
    }


def _norm_paths(num_layers: int) -> set[str]:
    paths = {
        f"model.layers.{index}.{name}"
        for index in range(num_layers)
        for name in _LAYER_NORMS
    }
    paths.add("model.norm.norm")
    return paths


def _header_tensor(archive: Any, key: str, dtype: str, shape: tuple[int, ...]) -> int:
    if key not in archive.keys():
        raise ValueError(f"Missing VQ512 tensor {key}")
    entry = archive.get_slice(key)
    actual_shape = tuple(entry.get_shape())
    if entry.get_dtype() != dtype or actual_shape != shape:
        raise ValueError(f"Invalid dtype or shape for VQ512 tensor {key}")
    return prod(actual_shape) * _DTYPE_BYTES[dtype]


def _inspect_archive(archive: Any) -> dict[str, Any]:
    raw_metadata = archive.metadata() or {}
    if "e1_metadata" not in raw_metadata:
        raise ValueError("Safetensors archive has no e1_metadata header field")
    try:
        metadata = json.loads(raw_metadata["e1_metadata"])
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Safetensors e1_metadata is not valid JSON") from error
    if not isinstance(metadata, dict):
        raise ValueError("Safetensors e1_metadata must contain a JSON object")

    if metadata.get("codec_name") != "vq512_row":
        raise ValueError("Expected codec_name='vq512_row'")
    if metadata.get("rotation_basis") != "quarot_absorbable":
        raise ValueError("Expected rotation_basis='quarot_absorbable'")
    if metadata.get("runtime_fwht_count") != 2 or metadata.get("down_fwht") is not False:
        raise ValueError("VQ512 archive must use exactly two runtime FWHTs and no down-projection FWHT")
    vocab_size = _positive_int(metadata, "vocab_size")
    hidden_size = _positive_int(metadata, "hidden_size")
    num_layers = _positive_int(metadata, "num_hidden_layers")
    k512_rows = metadata.get("vocab_k512_rows", 0)
    if not isinstance(k512_rows, int) or isinstance(k512_rows, bool) or not 0 <= k512_rows <= vocab_size:
        raise ValueError("Invalid vocab_k512_rows metadata")
    if k512_rows and k512_rows % 8:
        raise ValueError("vocab_k512_rows must be divisible by eight")

    matrices = metadata.get("matrix_manifest")
    norms = metadata.get("norm_manifest")
    if not isinstance(matrices, list) or not isinstance(norms, list):
        raise ValueError("VQ512 metadata requires matrix_manifest and norm_manifest lists")
    body_entries = [entry for entry in matrices if isinstance(entry, dict) and entry.get("path") != _VOCAB]
    vocab_entries = [entry for entry in matrices if isinstance(entry, dict) and entry.get("path") == _VOCAB]
    if len(body_entries) + len(vocab_entries) != len(matrices):
        raise ValueError("Invalid matrix manifest entry")
    body_paths = [entry.get("path") for entry in body_entries]
    if (any(not isinstance(path, str) for path in body_paths)
            or len(body_paths) != len(set(body_paths)) or set(body_paths) != _body_paths(num_layers)):
        raise ValueError("Body matrix manifest does not cover all Qwen3 projections")
    norm_names = [entry.get("path") for entry in norms if isinstance(entry, dict)]
    if (len(norm_names) != len(norms) or any(not isinstance(path, str) for path in norm_names)
            or len(norm_names) != len(set(norm_names)) or set(norm_names) != _norm_paths(num_layers)):
        raise ValueError("Norm manifest does not cover all Qwen3 RMSNorms")

    keys = set(archive.keys())
    expected_keys: set[str] = set()
    norm_keys: set[str] = set()
    census: dict[str, int] = {
        "body_9bit_indices_bytes": 0,
        "body_codebooks_bytes": 0,
        "body_fp16_row_scales_bytes": 0,
        "vocab_bytes": 0,
        "norm_bytes": 0,
    }

    body_shapes: dict[str, tuple[int, int]] = {}
    for entry in body_entries:
        path = entry["path"]
        shape = entry.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or any(not isinstance(dim, int) or dim < 1 for dim in shape):
            raise ValueError(f"Invalid matrix shape for {path}")
        rows, cols = shape
        if entry.get("kind") != "vq512" or cols % 8 or entry.get("down_fwht"):
            raise ValueError(f"Invalid VQ512 body encoding for {path}")
        indices_key = entry.get("indices_key")
        scales_key = entry.get("scales_key")
        codebook_key = entry.get("codebook_key")
        if (indices_key, scales_key, codebook_key) != (f"{path}.indices", f"{path}.scales", f"{path}.codebook"):
            raise ValueError(f"Invalid tensor keys for {path}")
        body_shapes[path] = (rows, cols)
        index_count = rows * (cols // 8)
        packed_size = (index_count * 9 + 7) // 8
        census["body_9bit_indices_bytes"] += _header_tensor(archive, indices_key, "U8", (packed_size,))
        census["body_fp16_row_scales_bytes"] += _header_tensor(archive, scales_key, "F16", (rows,))
        census["body_codebooks_bytes"] += _header_tensor(archive, codebook_key, "F16", (512, 8))
        expected_keys.update((indices_key, scales_key, codebook_key))

    for path, (rows, cols) in body_shapes.items():
        name = path.rsplit(".", 1)[-1]
        layer_prefix = path.rsplit(".", 1)[0]
        if name in ("q_proj", "k_proj", "v_proj"):
            if cols != hidden_size:
                raise ValueError(f"Invalid input width for {path}")
            if name == "q_proj" and rows != hidden_size:
                raise ValueError(f"Invalid query projection shape for {path}")
        elif name == "o_proj":
            if (rows, cols) != (hidden_size, hidden_size):
                raise ValueError(f"Invalid output projection shape for {path}")
        elif name in ("gate_proj", "up_proj"):
            if cols != hidden_size:
                raise ValueError(f"Invalid MLP input width for {path}")
            sibling = f"{layer_prefix}.{'up_proj' if name == 'gate_proj' else 'gate_proj'}"
            if body_shapes[sibling][0] != rows:
                raise ValueError(f"Incompatible MLP projection shapes for {path}")
        elif name == "down_proj":
            if rows != hidden_size:
                raise ValueError(f"Invalid MLP output width for {path}")
            if body_shapes[f"{layer_prefix}.up_proj"][0] != cols:
                raise ValueError(f"Incompatible down projection shape for {path}")
    for index in range(num_layers):
        prefix = f"model.layers.{index}.self_attn"
        if body_shapes[f"{prefix}.k_proj"] != body_shapes[f"{prefix}.v_proj"]:
            raise ValueError(f"Key and value projection shapes differ in layer {index}")

    group_counts = {512: k512_rows, 256: vocab_size - k512_rows}
    if k512_rows:
        membership_key = "vocab.membership"
        census["vocab_bytes"] += _header_tensor(
            archive, membership_key, "U8", ((vocab_size + 7) // 8,),
        )
        expected_keys.add(membership_key)

    seen_ranges: dict[int | None, int] = {512: 0, 256: 0} if k512_rows else {None: 0}
    vocab_codebooks: set[str] = set()
    for entry in vocab_entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid vocabulary matrix manifest entry")
        group = entry.get("vocab_group")
        if group not in (None, 256, 512) or (group is None and k512_rows):
            raise ValueError("Invalid vocabulary group in matrix manifest")
        group_limit = group_counts.get(group, 0) if group in (256, 512) else (vocab_size if group is None and not k512_rows else 0)
        expected_kind = "vq512" if group == 512 else "vq256"
        shape = entry.get("shape")
        start, end = entry.get("row_start"), entry.get("row_end")
        if (not isinstance(shape, list) or len(shape) != 2 or shape[1] != hidden_size
                or any(not isinstance(dim, int) or dim < 1 for dim in shape)
                or not isinstance(start, int) or not isinstance(end, int)
                or start != seen_ranges.get(group) or end <= start or end - start != shape[0]
                or end > group_limit):
            raise ValueError("Invalid vocabulary row range or shape")
        if entry.get("kind") != expected_kind or shape[1] % 8:
            raise ValueError("Invalid tiered vocabulary encoding")
        prefix_group = str(group) if group is not None else "all"
        prefix = f"vocab.{prefix_group}.{start}"
        indices_key, scales_key = entry.get("indices_key"), entry.get("scales_key")
        codebook_key = entry.get("codebook_key")
        expected_codebook = f"vocab.k{512 if group == 512 else 256}.codebook"
        if (indices_key, scales_key, codebook_key) != (
                f"{prefix}.indices", f"{prefix}.scales", expected_codebook):
            raise ValueError("Invalid vocabulary tensor keys")
        rows, cols = shape
        index_count = rows * (cols // 8)
        index_bytes = (index_count * 9 + 7) // 8 if group == 512 else index_count
        census["vocab_bytes"] += _header_tensor(archive, indices_key, "U8", (index_bytes,))
        census["vocab_bytes"] += _header_tensor(archive, scales_key, "F16", (rows,))
        expected_keys.update((indices_key, scales_key))
        vocab_codebooks.add(codebook_key)
        seen_ranges[group] = end

    expected_groups = (512, 256) if k512_rows else (None,)
    for group in expected_groups:
        expected_size = group_counts[group] if group is not None else vocab_size
        if seen_ranges.get(group, 0) != expected_size:
            raise ValueError("Vocabulary manifest does not cover each tier")
    expected_vocab_books = {
        f"vocab.k{size}.codebook" for size, count in group_counts.items() if count
    }
    if vocab_codebooks != expected_vocab_books:
        raise ValueError("Vocabulary manifest does not reference the expected codebooks")
    for key in vocab_codebooks:
        size = 512 if key.endswith("k512.codebook") else 256
        census["vocab_bytes"] += _header_tensor(archive, key, "F16", (size, 8))
        expected_keys.add(key)

    hidden_norm_paths = {
        "model.norm.norm",
        *(f"model.layers.{index}.{name}" for index in range(num_layers)
          for name in ("input_layernorm", "post_attention_layernorm")),
    }
    qk_norm_paths = {
        f"model.layers.{index}.{name}" for index in range(num_layers)
        for name in ("self_attn.q_norm", "self_attn.k_norm")
    }
    qk_widths: dict[int, int] = {}
    for entry in norms:
        key = entry.get("tensor_key")
        path = entry["path"]
        if not isinstance(key, str) or not key or key in norm_keys:
            raise ValueError("Invalid or duplicate norm tensor key")
        width = hidden_size if path in hidden_norm_paths else None
        if path in qk_norm_paths:
            width = None
        if width is not None:
            census["norm_bytes"] += _header_tensor(archive, key, "F32", (width,))
        else:
            if key not in keys:
                raise ValueError(f"Missing VQ512 tensor {key}")
            tensor = archive.get_slice(key)
            shape = tuple(tensor.get_shape())
            if tensor.get_dtype() != "F32" or len(shape) != 1 or shape[0] < 1:
                raise ValueError(f"Invalid dtype or shape for VQ512 tensor {key}")
            if path in qk_norm_paths:
                layer = int(path.split(".")[2])
                if shape[0] & (shape[0] - 1) or hidden_size % shape[0]:
                    raise ValueError(f"Invalid attention norm width for {path}")
                qk_widths.setdefault(layer, shape[0])
                if qk_widths[layer] != shape[0]:
                    raise ValueError("Query and key norm widths differ")
            census["norm_bytes"] += prod(shape) * _DTYPE_BYTES["F32"]
        expected_keys.add(key)
        norm_keys.add(key)

    if len(set(qk_widths.values())) > 1:
        raise ValueError("Query and key norm widths differ across decoder layers")

    if keys != expected_keys:
        missing = expected_keys - keys
        extra = keys - expected_keys
        detail = sorted(missing or extra)
        raise ValueError(f"Safetensors keys do not match the manifests: {', '.join(detail)}")
    packed_names = metadata.get("packed_tensor_names")
    norm_names = metadata.get("norm_tensor_names")
    if packed_names is not None and (
            not isinstance(packed_names, list)
            or any(not isinstance(name, str) for name in packed_names)
            or set(packed_names) != expected_keys - norm_keys):
        raise ValueError("packed_tensor_names disagrees with the tensor manifests")
    if norm_names is not None and (
            not isinstance(norm_names, list)
            or any(not isinstance(name, str) for name in norm_names)
            or set(norm_names) != norm_keys):
        raise ValueError("norm_tensor_names disagrees with the tensor manifests")

    total = sum(census.values())
    declared = metadata.get("exact_packed_payload_bytes")
    if not isinstance(declared, int) or isinstance(declared, bool) or declared != total:
        raise ValueError(f"exact_packed_payload_bytes does not match the header census ({total} bytes)")
    if "payload_tensor_bytes" in metadata and metadata["payload_tensor_bytes"] != total:
        raise ValueError("payload_tensor_bytes does not match the safetensors header census")
    return {
        **census,
        "total_payload_bytes": total,
        "metadata": metadata,
    }


def inspect_vq512_safetensors(path: Path) -> dict[str, Any]:
    """Read metadata and tensor headers, counting payload bytes without loading weights."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        result = _inspect_archive(archive)
    return {**result, "file_size_bytes": path.stat().st_size}


def _validate_config_manifest(model: Qwen3ForCausalLM, metadata: dict[str, Any]) -> None:
    if model.config.hidden_size != metadata["hidden_size"]:
        raise ValueError("Qwen3 config hidden_size disagrees with VQ512 metadata")
    if model.config.num_hidden_layers != metadata["num_hidden_layers"]:
        raise ValueError("Qwen3 config layer count disagrees with VQ512 metadata")
    if model.config.vocab_size != metadata["vocab_size"]:
        raise ValueError("Qwen3 config vocabulary size disagrees with VQ512 metadata")
    if "intermediate_size" in metadata and model.config.intermediate_size != metadata["intermediate_size"]:
        raise ValueError("Qwen3 config intermediate_size disagrees with VQ512 metadata")
    for entry in metadata["matrix_manifest"]:
        if entry["path"] == _VOCAB:
            continue
        module = model.get_submodule(entry["path"])
        if tuple(module.weight.shape) != tuple(entry["shape"]):
            raise ValueError(f"VQ512 matrix shape does not match Qwen3 config for {entry['path']}")
        if getattr(module, "bias", None) is not None:
            raise ValueError(f"VQ512 format does not contain a bias for {entry['path']}")
    for entry in metadata["norm_manifest"]:
        path = "model.norm" if entry["path"] == "model.norm.norm" else entry["path"]
        module = model.get_submodule(path)
        if module.weight.ndim != 1:
            raise ValueError(f"Invalid Qwen3 RMSNorm shape for {entry['path']}")


def load_vq512_qwen3(
    safetensors_path: Path,
    config_source: str | Path = DEFAULT_CONFIG,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> Qwen3ForCausalLM:
    """Materialize a packed archive as a tied, dense Qwen3 inference model."""
    target = torch.device(device)
    census = inspect_vq512_safetensors(safetensors_path)
    metadata = census["metadata"]
    config = Qwen3Config.from_pretrained(config_source, local_files_only=local_files_only)
    config.dtype = dtype
    config.vocab_size = metadata["vocab_size"]
    config.tie_word_embeddings = True

    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    _validate_config_manifest(model, metadata)
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as archive:
        for entry in metadata["matrix_manifest"]:
            if entry["path"] == _VOCAB:
                continue
            rows, cols = entry["shape"]
            indices = archive.get_tensor(entry["indices_key"]).to(target)
            codebook = archive.get_tensor(entry["codebook_key"]).to(target)
            scales = archive.get_tensor(entry["scales_key"]).to(target)
            weight = unpack_vq512_matrix(indices, codebook, scales, rows, cols, dtype=dtype)
            module = model.get_submodule(entry["path"])
            module.weight = nn.Parameter(weight, requires_grad=False)

        vocab_weight = unpack_tiered_vocab(archive, metadata, dtype=dtype).to(target)
        model.model.embed_tokens.weight = nn.Parameter(vocab_weight, requires_grad=False)

        model.model.norm = RotatedFinalRMSNorm(model.model.norm, rotate_output=True)
        for entry in metadata["norm_manifest"]:
            key = entry["tensor_key"]
            weight = archive.get_tensor(key).to(target, copy=True)
            path = entry["path"]
            if path == "model.norm.norm":
                norm = model.model.norm.norm
            else:
                norm = model.get_submodule(path)
            if weight.ndim != 1 or weight.shape != norm.weight.shape:
                raise ValueError(f"VQ512 norm shape does not match Qwen3 config for {path}")
            model.set_submodule(
                path,
                _RMSNorm(weight, norm.variance_epsilon),
            )

    model.lm_head.weight = model.model.embed_tokens.weight
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise AssertionError("Qwen3 vocabulary weights are not tied")
    with torch.device("cpu"):
        rotary = type(model.model.rotary_emb)(model.config)
    model.model.rotary_emb = rotary.to(target)
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError("VQ512 archive and Qwen3 config leave model parameters uninitialized")
    return model.eval()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args(argv)
    if args.inspect_only:
        result = inspect_vq512_safetensors(args.model)
    else:
        model = load_vq512_qwen3(args.model, args.config)
        result = {
            "model": str(args.model),
            "loaded": True,
            "vocab_size": model.config.vocab_size,
            "num_hidden_layers": model.config.num_hidden_layers,
        }
    if args.sha256:
        result["sha256"] = _sha256(args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
