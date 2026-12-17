"""Qwen3 residual-stream and value-head Hadamard rotations."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import torch
from torch import nn

from .binary17b_lab import DEFAULT_RHO_NORM_MIN, _row_slices, prepare_student

if TYPE_CHECKING:
    from transformers import Qwen3Config, Qwen3ForCausalLM


def _validate_width(width: int) -> None:
    if width < 1 or width & (width - 1):
        raise ValueError("Hadamard width must be a positive power of two")


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Apply the normalized Walsh-Hadamard transform along the last dimension."""
    if x.ndim == 0 or not x.is_floating_point():
        raise ValueError("FWHT requires a floating-point tensor with at least one dimension")
    width = x.shape[-1]
    _validate_width(width)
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
    """Apply the original final RMSNorm in its original basis."""

    def __init__(self, norm: nn.Module, *, rotate_output: bool = True):
        super().__init__()
        self.norm = norm
        self.rotate_output = bool(rotate_output)
        self.training = norm.training

    @property
    def base_weight(self) -> torch.Tensor:
        return self.norm.base_weight

    @property
    def log_gain(self) -> nn.Parameter:
        return self.norm.log_gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(fwht(x))
        return fwht(out) if self.rotate_output else out


def enable_unrotated_tied_vocab(model) -> None:
    """Keep embedding lookups in the rotated residual basis and the tied head unrotated."""
    if not isinstance(model.model.norm, RotatedFinalRMSNorm):
        raise ValueError("Unrotated tied vocabulary requires a QuaRot final norm")
    if model.lm_head is not model.model.embed_tokens:
        raise ValueError("Unrotated tied vocabulary requires one shared embedding and LM-head module")

    vocab = model.model.embed_tokens
    before = None
    if not getattr(vocab, "_fwht_embed_output", False):
        from .binary17b_lab import q10_byte_census

        before = q10_byte_census(model)
        original_embed = vocab.embed

        def fwht_embed(ids):
            out = original_embed(ids)
            return fwht(out.float()).to(out.dtype)

        vocab.embed = fwht_embed
        vocab._fwht_embed_output = True
    model.model.norm.rotate_output = False

    if model.lm_head is not model.model.embed_tokens:
        raise AssertionError("Embedding and LM-head modules were separated")
    if before is not None and q10_byte_census(model) != before:
        raise AssertionError("Unrotated embedding wrapper changed the Q1_0 payload")


@torch.no_grad()
def convert_tied_vocab_to_unrotated_teacher(
    student, teacher, *, lab, init_scale_mult: float = 1.0, lat_clip: float = 4.0,
) -> None:
    """Initialize the tied vocabulary from the unrotated teacher embedding."""
    if not isinstance(student.model.norm, RotatedFinalRMSNorm):
        raise ValueError("Unrotated tied vocabulary requires a QuaRot final norm")
    if student.lm_head is not student.model.embed_tokens:
        raise ValueError("Unrotated tied vocabulary requires a tied embedding and LM head")
    module = student.lm_head
    if not isinstance(module, lab.Q10TiedVocab):
        raise ValueError("Unrotated tied vocabulary requires a quantized tied vocabulary")
    if not math.isfinite(init_scale_mult) or init_scale_mult <= 0.0:
        raise ValueError("init_scale_mult must be finite and positive")
    if not math.isfinite(lat_clip) or lat_clip <= 0.0:
        raise ValueError("lat_clip must be finite and positive")

    embedding = teacher.model.embed_tokens.weight[:module.out_features].detach()
    assert embedding.shape == (module.out_features, module.in_features)
    for rows in lab._row_slices(embedding.shape):
        groups = embedding[rows].to(device=module.s0.device, dtype=torch.float32).unflatten(
            1, (-1, lab.GROUP_SIZE),
        )
        s0_raw = groups.abs().mean(-1).clamp_min_(1e-6)
        module.s0[rows].copy_(s0_raw * init_scale_mult)
        module.phi[rows].zero_()
        signs = lab.sign_nz(groups, dtype=torch.int8)
        if module.mode == "ctrl_zeroflip":
            module._buffers["signs"][rows].copy_(signs)
        elif hasattr(module, "w_lat"):
            latent = (groups / s0_raw.unsqueeze(-1)).clamp_(-lat_clip, lat_clip)
            latent.masked_fill_(latent == 0, min(1e-6, lat_clip))
            module.w_lat[rows].copy_(latent)
        else:
            raise ValueError(f"Unsupported tied-vocabulary mode {module.mode!r}")

    enable_unrotated_tied_vocab(student)


def _rotate_rows_(weight: torch.Tensor, gamma: torch.Tensor | None = None) -> None:
    # Bound the FP32 workspace for large matrices such as the tied vocabulary.
    for rows in _row_slices(weight.shape):
        block = weight[rows].float().contiguous()
        if gamma is not None:
            block = block * gamma
        weight[rows].copy_(fwht(block))


def _validate_value_head_rotation(attn: nn.Module, config: Qwen3Config) -> int:
    if hasattr(attn, "v_norm"):
        raise ValueError("The Qwen3 value-head rotation requires linear values without v_norm")
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads:
        raise ValueError("Qwen3 attention heads must be a positive multiple of its KV heads")
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = attn.v_proj.out_features // num_kv_heads
    _validate_width(head_dim)
    if attn.v_proj.out_features != num_kv_heads * head_dim:
        raise ValueError("v_proj.out_features must equal num_key_value_heads * head_dim")
    if attn.o_proj.in_features != num_heads * head_dim:
        raise ValueError("o_proj.in_features must equal num_attention_heads * head_dim")
    return head_dim


@torch.no_grad()
def rotate_qwen3_residual(
    model: Qwen3ForCausalLM, *, wrap_final_norm: bool = True, inplace: bool = False,
    include_v_o_head_hadamard: bool = True,
) -> Qwen3ForCausalLM:
    """Rotate a Qwen3 model's residual stream and, by default, its value heads."""
    _validate_width(model.config.hidden_size)
    tied = model.model.embed_tokens.weight is model.lm_head.weight
    if not tied and getattr(model.config, "tie_word_embeddings", True):
        raise ValueError("The Qwen3 residual rotation requires tied embeddings")
    head_dims = None
    if include_v_o_head_hadamard:
        head_dims = [
            _validate_value_head_rotation(layer.self_attn, model.config)
            for layer in model.model.layers
        ]
    if not inplace:
        model = copy.deepcopy(model)

    for index, layer in enumerate(model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        for norm, projections in (
            (layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj)),
            (layer.post_attention_layernorm, (mlp.gate_proj, mlp.up_proj)),
        ):
            gamma = norm.weight.float()
            for projection in projections:
                _rotate_rows_(projection.weight, gamma)
            norm.weight.fill_(1)

        for projection in (attn.o_proj, mlp.down_proj):
            _rotate_rows_(projection.weight.T)
            if projection.bias is not None:
                projection.bias.copy_(fwht(projection.bias.float()))

        if head_dims is not None:
            head_dim = head_dims[index]
            # The same transform cancels across attention for each repeated KV head.
            _rotate_rows_(attn.v_proj.weight.T.unflatten(-1, (-1, head_dim)))
            _rotate_rows_(attn.o_proj.weight.unflatten(-1, (-1, head_dim)))
            if attn.v_proj.bias is not None:
                bias = attn.v_proj.bias.view(-1, head_dim)
                bias.copy_(fwht(bias.float()))

    _rotate_rows_(model.model.embed_tokens.weight)
    if not tied:
        _rotate_rows_(model.lm_head.weight)
    if wrap_final_norm:
        model.model.norm = RotatedFinalRMSNorm(model.model.norm)
    return model


def prepare_quarot_student(
    teacher: Qwen3ForCausalLM, mode: str, *, return_reference: bool = False,
    include_v_o_head_hadamard: bool = True, grad_floor_mode: str = "absolute",
    freeze_hard_analytical_scale: bool = False, lowrank_ranks: tuple[int, ...] | list[int] | None = None,
    prog_normalizer: str = "tanh", rho_skip_qk: bool = False, rho_norm_min: float = DEFAULT_RHO_NORM_MIN,
    **prepare_kwargs,
) -> Qwen3ForCausalLM | tuple[Qwen3ForCausalLM, Qwen3ForCausalLM]:
    """Rotate before Q1_0 initialization and optionally return the pre-quantization reference."""
    rotated_teacher = rotate_qwen3_residual(
        teacher, wrap_final_norm=False, include_v_o_head_hadamard=include_v_o_head_hadamard,
    )
    student = prepare_student(rotated_teacher, mode, grad_floor_mode=grad_floor_mode,
                              freeze_hard_analytical_scale=freeze_hard_analytical_scale,
                              prog_normalizer=prog_normalizer, rho_skip_qk=rho_skip_qk, rho_norm_min=rho_norm_min,
                              lowrank_ranks=lowrank_ranks, **prepare_kwargs)
    student.model.norm = RotatedFinalRMSNorm(student.model.norm)
    if return_reference:
        return student, rotated_teacher
    return student
