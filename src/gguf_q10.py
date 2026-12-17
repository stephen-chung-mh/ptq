"""Little-endian GGUF v3 reader for Bonsai's F32 and Q1_0 tensors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import torch

F32 = 0
Q1_0 = 41
GROUP_SIZE = 128
BLOCK_BYTES = 18
BONSAI_VOCAB_SIZE = 151_669
BONSAI_LAYERS = 28

PROJECTIONS = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
NORMS = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ttype: int
    offset: int

    @property
    def shape(self) -> tuple[int, ...]:
        return self.dims[::-1]

    @property
    def nbytes(self) -> int:
        elements = math.prod(self.dims)
        if self.ttype == F32:
            return 4 * elements
        if self.ttype == Q1_0 and self.dims[0] % GROUP_SIZE == 0:
            return elements // GROUP_SIZE * BLOCK_BYTES
        raise ValueError(f"Unsupported GGUF tensor type or dimensions for {self.name}")


def _read_exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise EOFError(f"Truncated GGUF at byte {f.tell()}")
    return data


def _unpack(f, fmt):
    return struct.unpack("<" + fmt, _read_exact(f, struct.calcsize("<" + fmt)))[0]


def _string(f):
    return _read_exact(f, _unpack(f, "Q")).decode("utf-8")


_SCALAR_FORMATS = ("B", "b", "H", "h", "I", "i", "f", "?")
_SCALAR_FORMATS = dict(enumerate(_SCALAR_FORMATS)) | {10: "Q", 11: "q", 12: "d"}


def _metadata_value(f, kind):
    if kind in _SCALAR_FORMATS:
        return _unpack(f, _SCALAR_FORMATS[kind])
    if kind == 8:
        return _string(f)
    if kind == 9:
        element_type, count = _unpack(f, "I"), _unpack(f, "Q")
        if element_type in _SCALAR_FORMATS:
            fmt = "<" + _SCALAR_FORMATS[element_type]
            raw = _read_exact(f, count * struct.calcsize(fmt))
            return [item for (item,) in struct.iter_unpack(fmt, raw)]
        return [_metadata_value(f, element_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF metadata type {kind}")


def read_gguf_metadata_and_tensors(path):
    """Return metadata, a name-to-TensorInfo dict, and the aligned data base offset."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        if _read_exact(f, 4) != b"GGUF" or _unpack(f, "I") != 3:
            raise ValueError(f"Expected a little-endian GGUF v3 file at {path}")
        tensor_count, metadata_count = _unpack(f, "Q"), _unpack(f, "Q")
        metadata = {}
        for _ in range(metadata_count):
            key = _string(f)
            if key in metadata:
                raise ValueError(f"Duplicate GGUF metadata key {key}")
            metadata[key] = _metadata_value(f, _unpack(f, "I"))

        infos = {}
        for _ in range(tensor_count):
            name = _string(f)
            rank = _unpack(f, "I")
            if not 1 <= rank <= 4 or name in infos:
                raise ValueError(f"Invalid or duplicate GGUF tensor {name}")
            dims = tuple(_unpack(f, "Q") for _ in range(rank))
            if not all(dims):
                raise ValueError(f"Zero-length dimension for GGUF tensor {name}")
            infos[name] = TensorInfo(name, dims, _unpack(f, "I"), _unpack(f, "Q"))

        alignment = metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment < 8 or alignment % 8:
            raise ValueError(f"Invalid GGUF alignment {alignment!r}")
        data_start = (f.tell() + alignment - 1) // alignment * alignment

    end = data_start
    for info in sorted(infos.values(), key=lambda item: item.offset):
        start = data_start + info.offset
        if info.offset % alignment or start < end or start >= size:
            raise ValueError(f"Invalid GGUF data offset for {info.name}")
        end = start + (info.nbytes if info.ttype in (F32, Q1_0) else 0)
        if end > size:
            raise EOFError(f"Truncated GGUF tensor {info.name}")
    return metadata, infos, data_start


_Q10_BLOCK = np.dtype([("scale", "<f2"), ("bits", "u1", (16,))])


def iter_q10_blocks(f, data_start, info, *, blocks_per_chunk=32768):
    """Yield flat FP32 scales and LSB-first int8 signs in serialized block order."""
    if info.ttype != Q1_0:
        raise ValueError(f"{info.name} is not Q1_0")
    count = info.nbytes // BLOCK_BYTES
    f.seek(data_start + info.offset)
    for start in range(0, count, blocks_per_chunk):
        length = min(blocks_per_chunk, count - start)
        raw = _read_exact(f, length * BLOCK_BYTES)
        blocks = np.frombuffer(raw, dtype=_Q10_BLOCK)
        signs = np.unpackbits(blocks["bits"], axis=1, bitorder="little").view(np.int8)
        signs *= 2
        signs -= 1
        yield blocks["scale"].astype(np.float32), signs


def dequantize_gguf_tensor(f, data_start, info) -> torch.Tensor:
    if info.ttype == F32:
        f.seek(data_start + info.offset)
        values = np.frombuffer(_read_exact(f, info.nbytes), dtype="<f4").astype(np.float32)
    elif info.ttype == Q1_0:
        values = np.empty((info.nbytes // BLOCK_BYTES, GROUP_SIZE), dtype=np.float32)
        start = 0
        for scales, signs in iter_q10_blocks(f, data_start, info):
            end = start + len(scales)
            np.multiply(scales[:, None], signs, out=values[start:end])
            start = end
    else:
        raise ValueError(f"Unsupported GGUF type {info.ttype} for {info.name}")
    return torch.from_numpy(values.reshape(info.shape))


def bonsai_17b_config(qwen3_config_path, *, use_yarn=False, dtype=torch.bfloat16):
    from transformers import Qwen3Config

    config = Qwen3Config.from_pretrained(qwen3_config_path, local_files_only=True)
    config.vocab_size = BONSAI_VOCAB_SIZE
    config.tie_word_embeddings = True
    config.use_cache = False
    config.dtype = dtype
    config.rope_theta = 1_000_000.0
    config.rope_scaling = None
    rope = {"rope_type": "default"}
    if use_yarn:
        rope = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}
        config.rope_scaling = rope.copy()
    # Transformers 5 uses rope_parameters internally. rope_scaling is the v4 name.
    if hasattr(config, "rope_parameters"):
        config.rope_parameters = {**rope, "rope_theta": config.rope_theta}
    return config


def bonsai_17b_mapping(infos, model):
    """Validate every GGUF tensor against Qwen3's state dict, including its type."""
    mapping = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
    quantized = {"token_embd.weight"}
    for layer in range(BONSAI_LAYERS):
        for gguf, hf in (PROJECTIONS | NORMS).items():
            name = f"blk.{layer}.{gguf}.weight"
            mapping[name] = f"model.layers.{layer}.{hf}.weight"
            if gguf in PROJECTIONS:
                quantized.add(name)

    if set(infos) != set(mapping):
        raise ValueError(f"GGUF tensor mismatch. Missing {sorted(mapping.keys() - infos.keys())}. "
                         f"Unexpected {sorted(infos.keys() - mapping.keys())}.")
    state = model.state_dict()
    expected = set(mapping.values()) | {"lm_head.weight"}
    if set(state) != expected or state["lm_head.weight"].shape != state["model.embed_tokens.weight"].shape:
        raise ValueError("Expected the tied Qwen3-1.7B state dict")
    for name, key in mapping.items():
        info = infos[name]
        expected_type = Q1_0 if name in quantized else F32
        if info.shape != tuple(state[key].shape) or info.ttype != expected_type:
            raise ValueError(f"Unexpected GGUF shape or type for {name}: {info.shape}, {info.ttype}")
    return mapping


def load_bonsai_17b_into_qwen3(gguf_path, qwen3_config_path, *, use_yarn=False, dtype=torch.bfloat16):
    from transformers import Qwen3ForCausalLM

    metadata, infos, data_start = read_gguf_metadata_and_tensors(gguf_path)
    if metadata.get("general.architecture") != "qwen3":
        raise ValueError("Expected a Qwen3 GGUF")
    config = bonsai_17b_config(qwen3_config_path, use_yarn=use_yarn, dtype=dtype)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    mapping = bonsai_17b_mapping(infos, model)
    with Path(gguf_path).open("rb") as f:
        state = {name: dequantize_gguf_tensor(f, data_start, infos[gguf]).to(dtype)
                 for gguf, name in mapping.items()}
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    # Rotary frequencies are nonpersistent buffers, so they are absent from the state dict.
    with torch.device("cpu"):
        model.model.rotary_emb = type(model.model.rotary_emb)(config)
    return model.requires_grad_(False).eval()


@torch.no_grad()
def load_bonsai_8b_into_qwen3(gguf_path, qwen3_config_path, device, *, dtype=torch.bfloat16):
    """Load the untied 36-layer Qwen3 GGUF one tensor at a time."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    metadata, infos, data_start = read_gguf_metadata_and_tensors(gguf_path)
    if metadata.get("general.architecture") != "qwen3" or metadata.get("qwen3.block_count") != 36:
        raise ValueError("Expected a Bonsai-8B Qwen3 GGUF")
    config = Qwen3Config.from_pretrained(qwen3_config_path, local_files_only=True)
    config.vocab_size = infos["token_embd.weight"].shape[0]
    config.tie_word_embeddings = False
    config.max_position_embeddings = metadata["qwen3.context_length"]
    config.rms_norm_eps = metadata["qwen3.attention.layer_norm_rms_epsilon"]
    config.rope_parameters = dict(rope_type=metadata["qwen3.rope.scaling.type"],
                                  rope_theta=metadata["qwen3.rope.freq_base"],
                                  factor=metadata["qwen3.rope.scaling.factor"],
                                  original_max_position_embeddings=metadata["qwen3.rope.scaling.original_context_length"])
    config._attn_implementation = "sdpa"
    config.use_cache = True
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    mapping = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight",
               "output_norm.weight": "model.norm.weight"}
    for layer in range(config.num_hidden_layers):
        for gguf, hf in (PROJECTIONS | NORMS).items():
            mapping[f"blk.{layer}.{gguf}.weight"] = f"model.layers.{layer}.{hf}.weight"
    state = model.state_dict()
    if mapping.keys() != infos.keys() or set(mapping.values()) != state.keys():
        raise ValueError("Bonsai-8B GGUF tensor names differ from the Qwen3 configuration")
    with Path(gguf_path).open("rb") as f:
        for name, key in mapping.items():
            info = infos[name]
            expected_type = F32 if "norm" in name else Q1_0
            if info.shape != tuple(state[key].shape) or info.ttype != expected_type:
                raise ValueError(f"Unexpected GGUF shape or type for {name}: {info.shape}, {info.ttype}")
            if info.ttype == F32:
                weight = dequantize_gguf_tensor(f, data_start, info).to(device=device, dtype=dtype)
            else:
                weight = torch.empty(info.shape, device=device, dtype=dtype)
                blocks = weight.view(-1, GROUP_SIZE)
                start = 0
                for scales, signs in iter_q10_blocks(f, data_start, info):
                    end = start + len(scales)
                    # Each signed scale is exactly representable in the GGUF's FP16 format.
                    tile = np.multiply(scales[:, None], signs, dtype=np.float16)
                    blocks[start:end].copy_(torch.from_numpy(tile))
                    start = end
            owner, _, attr = key.rpartition(".")
            setattr(model.get_submodule(owner), attr, torch.nn.Parameter(weight, requires_grad=False))
    model.model.rotary_emb = type(model.model.rotary_emb)(config, device=device)
    return model.eval().requires_grad_(False)
