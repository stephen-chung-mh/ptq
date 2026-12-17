"""Qwen3 Q1_0 quantization-aware training and full-vocabulary distillation."""

from __future__ import annotations

import copy
import math
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from statistics import fmean

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torch.optim.adamw import adamw

from .gguf_q10 import (BLOCK_BYTES, F32, GROUP_SIZE, NORMS, PROJECTIONS, bonsai_17b_mapping,
                       dequantize_gguf_tensor, iter_q10_blocks, read_gguf_metadata_and_tensors)

MODES = ("ctrl_zeroflip", "hard_ste", "squeeze_atanh", "bop2", "prog_dualscale")
LBA_MODES = ("median", "absolute")
HARD_MARGIN_CAP_MODES = ("relative", "absolute")
PROG_NORMALIZERS = ("tanh", "rho_group", "rms_group")
DEFAULT_RHO_NORM_MIN = 0.1
SPECTRAL_LAT_OPTIMIZERS = ("muon", "spectral_repro", "muon_ns")
LAT_OPTIMIZERS = ("factored_adamw", *SPECTRAL_LAT_OPTIMIZERS, "adamw_bf16")
_WEIGHT_CHUNK_ELEMENTS = 1 << 23
_LOWRANK_CHUNK_ELEMENTS = 1 << 20
_OPTIMIZER_CHUNK_ELEMENTS = 1 << 22
_KL_TILE_ELEMENTS = 1 << 22
_SPECTRAL_RANK = 64
_SPECTRAL_EXACT_DIM = 128


def sign_nz(x, *, dtype=None):
    return (x >= 0).to(dtype or x.dtype).mul_(2).sub_(1)


def _row_slices(shape, *, max_elements=_WEIGHT_CHUNK_ELEMENTS):
    rows = max(1, max_elements // math.prod(shape[1:]))
    for start in range(0, shape[0], rows):
        yield slice(start, min(start + rows, shape[0]))


def _rank_blocks(ranks):
    return (slice(start, end) for start, end in zip((0, *ranks), ranks))


def _latent_rows(source, rows, u, v, ranks):
    value = source[rows]
    if u is None:
        return value
    return value + _lowrank_delta_rows(u, v, rows, ranks).reshape_as(value)


def _lowrank_delta_rows(u, v, rows, ranks):
    # Keep each GEMM's reduction order fixed as new zero blocks are activated.
    with torch.autocast(device_type=u.device.type, enabled=False):
        first, *rest = _rank_blocks(ranks)
        delta = u[rows, first] @ v[:, first].T
        for block in rest:
            delta.add_(u[rows, block] @ v[:, block].T)
    return delta


class _EffectiveWeight(torch.autograd.Function):
    """Keep FP32 latent math in row chunks and rematerialize noisy masks in backward."""

    @staticmethod
    def values(source, kind, temperature, noise, rng):
        if kind == "hard":
            return sign_nz(source, dtype=torch.int8)
        if kind == "anneal":
            if rng is not None:
                sample = torch.randn(source.shape, dtype=source.dtype, device=source.device, generator=rng)
                return sample.mul_(noise).add_(source).div_(temperature).tanh_()
            return (source / temperature).tanh_()
        if kind == "progressive":
            return (source * temperature).tanh_()
        return source

    @staticmethod
    def generator(source, seed):
        return None if seed is None else torch.Generator(device=source.device).manual_seed(seed)

    @staticmethod
    def forward(ctx, source, scales, analytical, latent_scales, module, dtype, kind, seed,
                compute_aux, capture_grad, group_normalizer, *lowrank):
        u, v, ranks = lowrank if lowrank else (None, None, ())
        chunk_elements = _LOWRANK_CHUNK_ELEMENTS if lowrank else _WEIGHT_CHUNK_ELEMENTS
        temperature = module.prog_t if kind == "progressive" else module.temperature
        noise = module.noise_std
        normalizer = math.tanh(temperature) if kind == "progressive" and group_normalizer is None else 1.0
        rng = _EffectiveWeight.generator(source, seed)
        weight = torch.empty(source.shape, device=source.device, dtype=dtype)
        penalty = scales.new_zeros(())
        for rows in _row_slices(source.shape, max_elements=chunk_elements):
            value = _latent_rows(source, rows, u, v, ranks)
            if kind == "progressive":
                value = value / analytical[rows, :, None]
            m = _EffectiveWeight.values(value, kind, temperature, noise, rng)
            if compute_aux:
                if kind == "squeeze":
                    penalty += m.abs().sub_(module.squeeze_bound).relu_().square_().sum()
                else:
                    penalty += m.square().neg_().add_(1).sum()
            if kind == "progressive" and group_normalizer is None:
                m.div_(normalizer)
            weight[rows].copy_(scales[rows, :, None] * m)
        ctx.save_for_backward(source, scales, analytical, latent_scales, group_normalizer, u, v)
        ctx.settings = kind, temperature, noise, normalizer, seed, compute_aux, capture_grad
        ctx.ranks = ranks
        ctx.chunk_elements = chunk_elements
        ctx.module = module
        ctx.set_materialize_grads(False)
        return weight.flatten(1), penalty / source.numel()

    @staticmethod
    def backward(ctx, grad_weight, grad_penalty):
        source, scales, analytical, latent_scales, group_normalizer, u, v = ctx.saved_tensors
        kind, temperature, noise, normalizer, seed, compute_aux, capture_grad = ctx.settings
        module = ctx.module
        rng = _EffectiveWeight.generator(source, seed)
        grad_source = torch.empty_like(source) if ctx.needs_input_grad[0] else None
        grad_scale = torch.empty_like(scales) if grad_weight is not None else None
        ranks = ctx.ranks
        grad_u = torch.zeros_like(u) if ranks and ctx.needs_input_grad[11] else None
        grad_v = torch.zeros_like(v) if ranks and ctx.needs_input_grad[12] else None
        rank = ranks[-1] if ranks else 0
        if grad_weight is not None:
            grad_weight = grad_weight.reshape(source.shape)
            if capture_grad:
                module.accumulate_weight_grad(grad_weight)
        for rows in _row_slices(source.shape, max_elements=ctx.chunk_elements):
            value = _latent_rows(source, rows, u, v, ranks)
            if kind == "progressive":
                value = value / analytical[rows, :, None]
            m = _EffectiveWeight.values(value, kind, temperature, noise, rng)
            if grad_weight is not None:
                grad = grad_weight[rows].float()
                grad_scale[rows] = (grad * m).sum(-1).div_(normalizer)
            if grad_source is None and grad_u is None and grad_v is None:
                continue
            derivative = grad_source[rows] if grad_source is not None else torch.empty_like(value)
            if grad_weight is None:
                derivative.zero_()
            else:
                local_scales = scales if latent_scales is None else latent_scales
                torch.mul(grad, local_scales[rows, :, None], out=derivative)
            if kind == "hard":
                scale = analytical[rows, :, None] if analytical is not None else None
                if module.hard_margin_cap > 0.0 and module.lowrank_ranks is None:
                    derivative.mul_(value.abs() <= module.hard_margin_bound(scale))
                else:
                    if scale is not None:
                        value = value / scale
                    derivative.mul_(value.abs() <= module.lat_clip)
                if group_normalizer is not None:
                    derivative.div_(group_normalizer[rows, :, None])
            if kind in ("anneal", "progressive"):
                sech2 = m.square().neg_().add_(1)
                if grad_weight is not None:
                    floor = module.anneal_grad_floor
                    row_normalizer = normalizer if group_normalizer is None else group_normalizer[rows, :, None]
                    if kind == "progressive" and floor > 0 and module.grad_floor_mode == "relative":
                        derivative.mul_(sech2.clamp_min(floor).mul_(temperature / row_normalizer))
                    else:
                        tanh_grad = (sech2 * (temperature / row_normalizer) if kind == "progressive"
                                     else sech2 / temperature)
                        if floor > 0:
                            tanh_grad.clamp_min_(floor)
                        derivative.mul_(tanh_grad)
                        if floor > 0 and kind == "anneal":
                            derivative.mul_(value.abs() <= module.lat_clip)
            if compute_aux and grad_penalty is not None:
                coeff = (2 / source.numel()) * grad_penalty
                if kind == "squeeze":
                    derivative.add_(value.abs().sub_(module.squeeze_bound).relu_().mul_(value.sign()).mul_(coeff))
                elif kind in ("anneal", "progressive"):
                    penalty_grad = m.mul_(sech2)
                    if kind == "progressive":
                        penalty_grad.mul_(temperature).div_(analytical[rows, :, None])
                    else:
                        penalty_grad.div_(temperature)
                    derivative.sub_(penalty_grad.mul_(coeff))
            if grad_u is not None or grad_v is not None:
                grad_rows = derivative.flatten(1)
                with torch.autocast(device_type=source.device.type, enabled=False):
                    if grad_u is not None:
                        torch.mm(grad_rows, v[:, :rank], out=grad_u[rows, :rank])
                    if grad_v is not None:
                        grad_v[:, :rank].addmm_(grad_rows.T, u[rows, :rank])
        result = (grad_source, grad_scale, None, None, None, None, None, None, None, None, None)
        return (*result, grad_u, grad_v, None) if ranks else result


class _TeacherMixLinear(torch.autograd.Function):
    """Use the student weight in forward and mix only the activation backward transport."""

    @staticmethod
    def forward(ctx, x, weight, teacher_unit_rms, lam, renorm=False):
        if torch.is_autocast_enabled(x.device.type):
            # Autograd functions run forward without grad tracking. Keep its
            # detached weight cast out of the surrounding autocast cache.
            with torch.autocast(device_type=x.device.type, cache_enabled=False):
                y = F.linear(x, weight)
        else:
            y = F.linear(x, weight)
        ctx.save_for_backward(x, weight, teacher_unit_rms)
        ctx.lam = float(lam)
        ctx.renorm = bool(renorm)
        ctx.compute_dtype = y.dtype
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, teacher_unit_rms = ctx.saved_tensors
        lam = ctx.lam
        grad_x = grad_weight = None
        dtype = ctx.compute_dtype
        g2d = grad_output.reshape(-1, grad_output.shape[-1]).to(dtype)
        with torch.autocast(device_type=weight.device.type, enabled=False):
            if ctx.needs_input_grad[1]:
                x2d = x.reshape(-1, x.shape[-1]).to(dtype)
                grad_weight = torch.mm(g2d.T, x2d).to(weight.dtype)
            if ctx.needs_input_grad[0]:
                b_mat = weight.to(dtype)
                if lam:
                    b_mat = b_mat.mul(1.0 - lam)
                    for rows in _row_slices(weight.shape):
                        groups = weight.detach()[rows].to(dtype).unflatten(1, (-1, GROUP_SIZE))
                        rms_w = groups.to(torch.float32, copy=True).square_().mean(-1, keepdim=True)
                        rms_w = rms_w.sqrt_().to(dtype)
                        t_unit = teacher_unit_rms[rows].to(dtype).unflatten(1, (-1, GROUP_SIZE))
                        b_rows = b_mat[rows]
                        b_rows.add_((t_unit * rms_w).flatten(1), alpha=lam)
                        if ctx.renorm:
                            b_g = b_rows.unflatten(1, (-1, GROUP_SIZE))
                            rms_b = b_g.to(torch.float32, copy=True).square_().mean(-1, keepdim=True).sqrt_()
                            scale = torch.where(rms_b > 1e-6, rms_w.float() / rms_b.clamp_min(1e-6), 0.0)
                            b_g.mul_(scale.to(dtype))
                grad_x = torch.mm(g2d, b_mat).reshape_as(x).to(x.dtype)
        # Direct callers can omit renorm, which leaves four inputs in the autograd graph.
        return (grad_x, grad_weight, None, None, None)[:len(ctx.needs_input_grad)]


class Q10Linear(nn.Module):
    """Bias-free g128 linear with independent group scales."""

    def __init__(self, weight, mode, *, init_scale_mult=1.0, lat_clip=1.5, squeeze_bound=0.995,
                 beta_x=0.95, anneal_grad_floor=0.0, grad_floor_mode="absolute", prog_t=0.2,
                 lat_init_power=1.0, freeze_hard_analytical_scale=False, lowrank_ranks=None,
                 prog_normalizer="tanh", rho_norm_min=DEFAULT_RHO_NORM_MIN,
                 hard_margin_cap=0.0, hard_margin_cap_mode="relative"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown QAT mode {mode}")
        if weight.ndim != 2 or min(weight.shape) < 1 or weight.shape[1] % GROUP_SIZE:
            raise ValueError("Q1_0 requires positive matrix dimensions and in_features divisible by 128")
        if not (math.isfinite(lat_init_power) and 0 < lat_init_power <= 1.0):
            raise ValueError("The latent initialization power must be finite and in (0, 1]")
        if not (init_scale_mult > 0 and lat_clip > 0 and 0 < squeeze_bound <= 1 and 0 <= beta_x < 1):
            raise ValueError("Invalid Q1_0 initialization, clip, squeeze bound or activation EMA")
        if not (math.isfinite(anneal_grad_floor) and anneal_grad_floor >= 0):
            raise ValueError("The anneal gradient floor must be finite and nonnegative")
        if grad_floor_mode not in ("absolute", "relative"):
            raise ValueError(f"Unknown gradient floor mode {grad_floor_mode}")
        self.out_features, self.in_features = weight.shape
        self.lowrank_ranks = None if lowrank_ranks is None else tuple(lowrank_ranks)
        if self.lowrank_ranks is not None:
            ranks = self.lowrank_ranks
            if mode != "prog_dualscale":
                raise ValueError("Low-rank latents require prog_dualscale")
            if (not ranks or any(type(r) is not int or r < 1 for r in ranks)
                    or any(a >= b for a, b in zip(ranks, ranks[1:]))):
                raise ValueError("Low-rank stages must be strictly increasing positive integers")
            if ranks[-1] > min(weight.shape):
                raise ValueError("Maximum latent rank exceeds the smaller weight dimension")
            self.active_rank = ranks[0]
        self.mode = mode
        self.set_prog_normalizer(prog_normalizer, rho_norm_min)
        self.phase = {"squeeze_atanh": "squeeze", "prog_dualscale": "progressive"}.get(mode, "hard")
        self.temperature, self.noise_std = 1.0, 0.0
        self.set_prog_t(prog_t)
        self.hard_eval = False
        self.lat_clip, self.squeeze_bound, self.beta_x = lat_clip, squeeze_bound, beta_x
        self.set_hard_margin_cap(hard_margin_cap, hard_margin_cap_mode)
        self.anneal_grad_floor = anneal_grad_floor
        self.grad_floor_mode = grad_floor_mode
        self.freeze_hard_analytical_scale = freeze_hard_analytical_scale
        self._aux = None
        self._cached_weight = None
        self._bop_grad = None
        self.capture_bop_grad = True
        self.teacher_bwd_lambda = 0.0
        self.teacher_bwd_renorm = False
        self.register_buffer("_teacher_unit_rms", None, persistent=False)
        self.register_buffer("_fixed_analytical_scale", None, persistent=False)
        self.register_buffer("_frozen_hard_analytical_scale", None, persistent=False)

        groups = weight.detach().float().unflatten(1, (-1, GROUP_SIZE))
        s0 = groups.abs().mean(-1).clamp_min_(1e-6).mul_(init_scale_mult)
        self.register_buffer("s0", s0)
        self.phi = nn.Parameter(torch.zeros_like(s0))
        if mode in ("ctrl_zeroflip", "bop2"):
            self.register_buffer("signs", sign_nz(groups, dtype=torch.int8))
            if mode == "bop2":
                self.register_buffer("g_ema", torch.zeros_like(groups))
                self.register_buffer("x2_ema", groups.new_zeros(self.in_features))
                self.register_buffer("initial_signs", self.signs.clone())
        else:
            latent = groups / s0.unsqueeze(-1)
            if lat_init_power < 1.0:
                ratio = latent
                latent = sign_nz(ratio) * ratio.abs().clamp_min_(1e-6).pow_(lat_init_power)
                if mode == "prog_dualscale":
                    latent.div_(latent.abs().mean(-1, keepdim=True).clamp_min_(1e-6))
            if mode == "hard_ste":
                latent.clamp_(-lat_clip, lat_clip).masked_fill_(latent == 0, min(1e-6, lat_clip))
            if self.lowrank_ranks is None:
                self.w_lat = nn.Parameter(latent)
            else:
                self.register_buffer("w0", latent)
                self.lat_u = nn.Parameter(latent.new_zeros((self.out_features, ranks[-1])))
                v = latent.new_empty((self.in_features, ranks[-1]))
                for block in _rank_blocks(ranks):
                    v[:, block].normal_(std=1 / math.sqrt(block.stop - block.start))
                self.lat_v = nn.Parameter(v)

    def set_active_rank(self, rank):
        if self.lowrank_ranks is None or type(rank) is not int or rank not in self.lowrank_ranks:
            raise ValueError(f"Rank {rank} is not a configured low-rank stage")
        self.active_rank = rank

    def _active_ranks(self):
        return self.lowrank_ranks[:self.lowrank_ranks.index(self.active_rank) + 1]

    @torch.no_grad()
    def lowrank_delta_rms(self):
        if self.lowrank_ranks is None:
            raise ValueError("Delta RMS requires low-rank latents")
        ranks = self._active_ranks()
        sum_squares = self.w0.new_zeros((), dtype=torch.float64)
        for rows in _row_slices(self.w0.shape, max_elements=_LOWRANK_CHUNK_ELEMENTS):
            delta = _lowrank_delta_rows(self.lat_u, self.lat_v, rows, ranks)
            sum_squares.add_(delta.square_().sum(dtype=torch.float64))
        return (sum_squares / self.w0.numel()).sqrt().item()

    @property
    def u(self):
        return self.w_lat

    @property
    def theta(self):
        return self.w_lat

    @torch.no_grad()
    def _analytical_scale(self):
        if self.mode != "prog_dualscale":
            return self._fixed_analytical_scale
        if self.phase == "hard" and self._frozen_hard_analytical_scale is not None:
            return self._frozen_hard_analytical_scale
        analytical = torch.empty_like(self.s0)
        if self.lowrank_ranks is None:
            for rows in _row_slices(self.w_lat.shape):
                analytical[rows] = self.w_lat[rows].abs().mean(-1).clamp_min_(1e-6)
        else:
            ranks = self._active_ranks()
            for rows in _row_slices(self.w0.shape, max_elements=_LOWRANK_CHUNK_ELEMENTS):
                value = _latent_rows(self.w0, rows, self.lat_u, self.lat_v, ranks)
                analytical[rows] = value.abs_().mean(-1).clamp_min_(1e-6)
        if self.phase == "hard" and self._relative_hard_margin_cap():
            # Also initialize the hard scale when resuming a legacy dynamic-scale checkpoint.
            self._frozen_hard_analytical_scale = analytical
        return analytical

    @torch.no_grad()
    def _group_normalizer(self, analytical, kind):
        if self.mode != "prog_dualscale" or self.prog_normalizer == "tanh":
            return None
        normalizer = torch.empty_like(analytical, dtype=torch.float32)
        for rows, source in self._source_chunks():
            value = source.float() / analytical[rows, :, None].float()
            mean_square = value.square().mean(-1)
            mask = (sign_nz(source, dtype=torch.int8) if kind == "hard"
                    else _EffectiveWeight.values(value, "progressive", self.prog_t, 0.0, None))
            if self.prog_normalizer == "rho_group":
                ratio = (value * mask).mean(-1).div_(mean_square.clamp_min_(1e-12))
            else:
                rms = 1.0 if kind == "hard" else mask.square().mean(-1).sqrt_()
                ratio = rms / mean_square.sqrt_().clamp_min_(1e-12)
            normalizer[rows] = ratio.clamp_(self.rho_norm_min, 1e6)
        return normalizer

    @torch.no_grad()
    def freeze_signs(self):
        """Keep the progressive scale factor while replacing its latent with hard signs."""
        if self.mode != "prog_dualscale" or self.lowrank_ranks is not None:
            raise ValueError("Freezing progressive signs requires dense prog_dualscale latents")
        analytical = self._analytical_scale()
        normalizer = self._group_normalizer(analytical, "hard")
        self._fixed_analytical_scale = analytical if normalizer is None else analytical / normalizer
        self.register_buffer("signs", sign_nz(self.w_lat, dtype=torch.int8))
        del self.w_lat
        self.mode = "ctrl_zeroflip"
        self.phase = "hard"

    def _base_scales(self):
        return self.s0 * self.phi.clamp(-4.0, 4.0).exp()

    def _merge_scales(self, scales, analytical, normalizer=None):
        if normalizer is not None:
            analytical = analytical / normalizer
        if analytical is not None:
            scales = scales * analytical
        return scales.half().float() if self.hard_eval else scales

    def scales(self):
        analytical = self._analytical_scale()
        normalizer = self._group_normalizer(analytical, "hard" if self.hard_eval else self.phase)
        return self._merge_scales(self._base_scales(), analytical, normalizer)

    def _source_chunks(self):
        if self.lowrank_ranks is None:
            source = self.source()
            for rows in _row_slices(source.shape):
                yield rows, source[rows]
        else:
            ranks = self._active_ranks()
            for rows in _row_slices(self.w0.shape, max_elements=_LOWRANK_CHUNK_ELEMENTS):
                yield rows, _latent_rows(self.w0, rows, self.lat_u, self.lat_v, ranks)

    def source(self):
        if self.lowrank_ranks is not None:
            with torch.no_grad():
                source = torch.empty_like(self.w0)
                for rows, block in self._source_chunks():
                    source[rows] = block
                return source
        return self.signs if self.mode in ("ctrl_zeroflip", "bop2") else self.w_lat

    def effective_weight(self, *, dtype=torch.float32, return_aux=False):
        kind = "signs" if self.mode in ("ctrl_zeroflip", "bop2") else self.phase
        if self.hard_eval and kind != "signs":
            kind = "hard"
        compute_aux = kind in ("squeeze", "anneal", "progressive") and (
            return_aux or (self.training and torch.is_grad_enabled()
                           and (self.phi.requires_grad or any(p.requires_grad for p in self.parameters()))))
        seed = None
        if self.training and kind == "anneal" and self.noise_std > 0:
            seed = torch.empty((), dtype=torch.int64, device="cpu").random_().item()
        capture = self.training and not self.hard_eval and self.mode == "bop2" and self.capture_bop_grad
        analytical = self._analytical_scale()
        normalizer = self._group_normalizer(analytical, kind)
        base = self._base_scales()
        scales = self._merge_scales(base, analytical, normalizer)
        latent_scales = base.detach() if analytical is not None else None
        if self.lowrank_ranks is None:
            source, factors = self.source(), ()
        else:
            source, factors = self.w0, (self.lat_u, self.lat_v, self._active_ranks())
        weight, aux = _EffectiveWeight.apply(source, scales, analytical, latent_scales,
                                             self, dtype, kind, seed, compute_aux, capture, normalizer, *factors)
        if compute_aux and self.training and torch.is_grad_enabled():
            self._aux = aux
        return (weight, aux) if return_aux else weight

    @torch.no_grad()
    def enter_anneal_phase(self, eps=0.005):
        if self.mode != "squeeze_atanh" or self.phase != "squeeze" or not 0 < eps < 1:
            raise ValueError("atanh transition requires the squeeze phase and 0 < eps < 1")
        self.w_lat.clamp_(-(1 - eps), 1 - eps).atanh_()
        self.phase, self.temperature, self.noise_std = "anneal", 1.0, 0.0

    def set_anneal(self, temperature, noise_std):
        if not (temperature > 0 and noise_std >= 0):
            raise ValueError("Annealing requires positive temperature and nonnegative noise")
        self.temperature, self.noise_std = temperature, noise_std

    def set_prog_t(self, t):
        if not (math.isfinite(t) and t > 0):
            raise ValueError("Progressive sharpness must be finite and positive")
        self.prog_t = float(t)

    def set_prog_normalizer(self, normalizer, rho_norm_min):
        if normalizer not in PROG_NORMALIZERS:
            raise ValueError(f"Unknown progressive normalizer {normalizer}")
        if not 0 < rho_norm_min <= 1e6:
            raise ValueError("The group normalizer minimum must be in (0, 1e6]")
        self.prog_normalizer = normalizer
        self.rho_norm_min = float(rho_norm_min)

    @torch.no_grad()
    def enter_hard_phase(self):
        if (self.mode, self.phase) not in (("squeeze_atanh", "anneal"), ("prog_dualscale", "progressive")):
            raise ValueError("Hard polish requires the anneal or progressive phase")
        if self.mode == "prog_dualscale" and (self.freeze_hard_analytical_scale or self._relative_hard_margin_cap()):
            self._frozen_hard_analytical_scale = self._analytical_scale()
        self.phase = "hard"
        # A group-normalized transition evaluates the same latent on both sides.
        if self.prog_normalizer == "tanh" or self.mode != "prog_dualscale":
            self.project_latent()

    @torch.no_grad()
    def project_latent(self):
        # Keep the bulk inside the STE's active interval after AdamW updates.
        if self.lowrank_ranks is not None:
            return
        if self.phase == "hard" and self.hard_margin_cap > 0.0 and hasattr(self, "w_lat"):
            scale = self._analytical_scale() if self.hard_margin_cap_mode == "relative" else None
            bound = self.hard_margin_bound(scale.unsqueeze(-1) if scale is not None else None)
            self.w_lat.clamp_(-bound, bound)
            return
        if self.mode == "hard_ste" or (self.mode == "squeeze_atanh" and self.phase == "hard"):
            self.w_lat.clamp_(-self.lat_clip, self.lat_clip)
        elif self.mode == "prog_dualscale" and self.phase == "hard":
            frozen = self._frozen_hard_analytical_scale
            for rows in _row_slices(self.w_lat.shape):
                latent = self.w_lat[rows]
                if frozen is None:
                    bound = latent.abs().mean(-1, keepdim=True).clamp_min_(1e-6).mul_(self.lat_clip)
                else:
                    scale = frozen[rows, :, None]
                    bound = scale * self.lat_clip
                    # Round inward if division would put the boundary outside the STE mask.
                    bound = torch.where(bound / scale > self.lat_clip, bound.nextafter(torch.zeros_like(bound)), bound)
                latent.clamp_(-bound, bound)

    def set_hard_margin_cap(self, cap, mode):
        if not math.isfinite(cap) or mode not in HARD_MARGIN_CAP_MODES:
            raise ValueError("Hard margin capping requires a finite cap and a valid mode")
        self.hard_margin_cap, self.hard_margin_cap_mode = cap, mode

    def _relative_hard_margin_cap(self):
        # For a moving mean-absolute scale, a relative cap below one would shrink every step.
        return self.hard_margin_cap > 0.0 and self.hard_margin_cap_mode == "relative" and self.lowrank_ranks is None

    def hard_margin_bound(self, scale):
        if self.hard_margin_cap_mode == "absolute":
            return self.hard_margin_cap
        clip = min(self.lat_clip, self.hard_margin_cap)
        return clip if scale is None else scale * clip

    @torch.no_grad()
    def observe_input(self, x, *, square_sum=None):
        if square_sum is not None:
            x2 = x.detach().float().reshape(-1, self.in_features).square()
            square_sum.add_(x2.sum(0))
        elif self.mode == "bop2" and self.training and not self.hard_eval and self.phi.requires_grad:
            x2 = x.detach().float().reshape(-1, self.in_features).square().mean(0)
            self.x2_ema.mul_(self.beta_x).add_(x2, alpha=1 - self.beta_x)

    @torch.no_grad()
    def accumulate_weight_grad(self, grad):
        if self._bop_grad is None:
            self._bop_grad = grad.to(torch.float32, copy=True)
        else:
            self._bop_grad.add_(grad)

    @torch.no_grad()
    def bop2_step(self, *, beta_g=0.9, curv_coeff=1e-4, target_flip_frac=1e-4, min_tau=0.0):
        """Flip up to the layer budget. Flip-backs restore the initialization sign."""
        if self.mode != "bop2":
            raise ValueError("Bop2 flip steps require Bop2 weights")
        if not (0 <= beta_g < 1 and curv_coeff >= 0 and 0 <= target_flip_frac <= 1 and min_tau >= 0):
            raise ValueError("Invalid Bop2 momentum, curvature, flip rate or threshold")
        budget = int(target_flip_frac * self.signs.numel())
        if self._bop_grad is None:
            return self.signs.new_zeros(2, dtype=torch.long)
        self.g_ema.mul_(beta_g).add_(self._bop_grad, alpha=1 - beta_g)
        self._bop_grad = None
        if budget == 0:
            return self.signs.new_zeros(2, dtype=torch.long)
        scales = self.scales().unsqueeze(-1)
        delta = (self.g_ema * scales).mul_(self.signs).mul_(-2)
        if curv_coeff:
            delta.addcmul_(scales.square(), self.x2_ema.view(1, -1, GROUP_SIZE), value=2 * curv_coeff)
        scores, indices = delta.flatten().topk(budget, largest=False, sorted=False)
        flip = scores < -min_tau
        signs = self.signs.flatten()
        before = signs[indices]
        flip_back = flip & (before != self.initial_signs.flatten()[indices])
        signs[indices] = torch.where(flip, -before, before)
        momentum = self.g_ema.flatten()
        momentum[indices] = momentum[indices].masked_fill_(flip, 0)
        return torch.stack((flip.sum(), flip_back.sum()))

    def weight_for(self, dtype):
        if self._cached_weight is not None:
            return self._cached_weight
        return self.effective_weight(dtype=dtype)

    def forward(self, x):
        self.observe_input(x)
        weight = self.weight_for(x.dtype)
        if (self.training and not self.hard_eval and self.teacher_bwd_lambda > 0.0
                and self._teacher_unit_rms is not None and not isinstance(self, Q10TiedVocab)):
            return _TeacherMixLinear.apply(
                x, weight, self._teacher_unit_rms, self.teacher_bwd_lambda, self.teacher_bwd_renorm)
        return F.linear(x, weight)


class Q10TiedVocab(Q10Linear):
    """One parameter set and one noisy weight sample for embedding and LM projection."""

    def __init__(self, embedding, mode, *, lowrank_ranks=None, **kwargs):
        if lowrank_ranks is not None:
            raise ValueError("Low-rank latents are only supported for body projections")
        super().__init__(embedding.weight, mode, **kwargs)
        self.padding_idx = embedding.padding_idx
        self.num_embeddings, self.embedding_dim = self.out_features, self.in_features
        self.compute_dtype = embedding.weight.dtype
        self._reuse_weight = False

    def weight_for(self, dtype):
        weight = super().weight_for(dtype)
        if self._reuse_weight:
            self._cached_weight = weight
        return weight

    def forward(self, x):
        if x.is_floating_point():
            return super().forward(x)
        return self.embed(x)

    def embed(self, ids):
        return F.embedding(ids, self.weight_for(self.compute_dtype), padding_idx=self.padding_idx)


class MultiplicativeRMSNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.register_buffer("base_weight", norm.weight.detach().float().clone())
        self.log_gain = nn.Parameter(torch.zeros_like(self.base_weight))
        self.variance_epsilon = norm.variance_epsilon

    def weight(self):
        return self.base_weight * self.log_gain.clamp(-4, 4).exp()

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight().to(dtype) * x.to(dtype)


def body_paths(model):
    for layer in range(model.config.num_hidden_layers):
        for name in PROJECTIONS.values():
            yield f"model.layers.{layer}.{name}"


@torch.no_grad()
def attach_teacher_backward_reference(student, reference, *, eps=1e-6):
    """Attach group-normalized teacher weights from the student's projection basis."""
    for path in body_paths(student):
        module = student.get_submodule(path)
        weight = reference.get_submodule(path).weight.detach()
        unit_rms = torch.empty(weight.shape, device=module.s0.device, dtype=torch.bfloat16)
        for rows in _row_slices(weight.shape):
            groups = weight[rows].float().unflatten(1, (-1, GROUP_SIZE))
            rms_t = groups.square().mean(-1, keepdim=True).sqrt_().add_(eps)
            unit_rms[rows].copy_((groups / rms_t).flatten(1).to(torch.bfloat16))
        module._teacher_unit_rms = unit_rms


def norm_paths(model):
    yield "model.norm"
    for layer in range(model.config.num_hidden_layers):
        for name in NORMS.values():
            yield f"model.layers.{layer}.{name}"


def _begin_vocab_forward(model, _inputs):
    model.lm_head._reuse_weight = True


def _end_vocab_forward(model, _inputs, _output):
    model.lm_head._reuse_weight = False
    model.lm_head._cached_weight = None


def prepare_student(teacher, mode, *, vocab_size=None, quantize_vocab=True, freeze_vocab_signs=False,
                    anneal_grad_floor=0.0, grad_floor_mode="absolute", freeze_hard_analytical_scale=False,
                    lowrank_ranks=None, prog_normalizer="tanh", rho_skip_qk=False,
                    rho_norm_min=DEFAULT_RHO_NORM_MIN, **kwargs):
    """Clone the teacher, replace every Qwen3 projection and wrap its RMSNorms."""
    student = copy.deepcopy(teacher).requires_grad_(False)
    student.config.use_cache = False
    embed = student.model.embed_tokens
    if student.lm_head.weight is not embed.weight:
        raise ValueError("The Qwen3 student requires tied embeddings")
    vocab_size = embed.num_embeddings if vocab_size is None else vocab_size
    if not 0 < vocab_size <= embed.num_embeddings:
        raise ValueError("Student vocabulary must be a prefix of the teacher vocabulary")
    if vocab_size != embed.num_embeddings:
        embed.weight = nn.Parameter(embed.weight[:vocab_size].clone(), requires_grad=False)
        embed.num_embeddings = student.lm_head.out_features = vocab_size
        student.lm_head.weight = embed.weight
    student.config.vocab_size = student.vocab_size = student.model.vocab_size = vocab_size
    kwargs.update(anneal_grad_floor=anneal_grad_floor, grad_floor_mode=grad_floor_mode,
                  freeze_hard_analytical_scale=freeze_hard_analytical_scale, rho_norm_min=rho_norm_min)
    for path in body_paths(student):
        linear = student.get_submodule(path)
        if linear.bias is not None:
            raise ValueError(f"Expected a bias-free Qwen3 projection at {path}")
        normalizer = "tanh" if rho_skip_qk and path.endswith((".q_proj", ".k_proj")) else prog_normalizer
        student.set_submodule(path, Q10Linear(linear.weight, mode, lowrank_ranks=lowrank_ranks,
                                              prog_normalizer=normalizer, **kwargs))
    for path in norm_paths(student):
        student.set_submodule(path, MultiplicativeRMSNorm(student.get_submodule(path)))
    if quantize_vocab:
        vocab_mode = "ctrl_zeroflip" if freeze_vocab_signs else mode
        student.model.embed_tokens = student.lm_head = Q10TiedVocab(
            embed, vocab_mode, prog_normalizer="tanh" if rho_skip_qk else prog_normalizer, **kwargs)
        student.register_forward_pre_hook(_begin_vocab_forward)
        student.register_forward_hook(_end_vocab_forward, always_call=True)
    return student.train()


def quantized_modules(model):
    return sorted((module for module in model.modules() if isinstance(module, Q10Linear)),
                  key=lambda module: isinstance(module, Q10TiedVocab))


@torch.no_grad()
def amputate_latent_barriers(student, optimizer, *, tokens, tau, mode="median"):
    """Equalize dense body latents and discard their optimizer state."""
    if not 0 < tau < math.inf or mode not in LBA_MODES:
        raise ValueError("LBA requires a finite positive tau and a valid mode")
    modules = quantized_modules(student.model.layers)
    if not modules or any(m.mode != "prog_dualscale" or m.lowrank_ranks is not None for m in modules):
        raise ValueError("LBA requires dense prog_dualscale body latents")
    latents = [m.w_lat for m in modules]
    # Bound the pooled quantile sample while retaining exact per-tensor medians for projection.
    stride = max(1, math.ceil(sum(w.numel() for w in latents) / 65_536))
    before = []
    targets = []
    for w in latents:
        before.append(w.flatten()[::stride].abs().float())
        target = w.abs().median().clamp_min_(1e-6) * tau if mode == "median" else w.new_tensor(tau)
        targets.append(target)
    target_values = torch.stack(targets)
    if not bool((target_values.isfinite() & (target_values > 0)).all()):
        raise ValueError("LBA targets must be finite and positive in the latent dtype")

    flip_count = latents[0].new_zeros((), dtype=torch.long)
    for w, target in zip(latents, targets, strict=True):
        for rows in _row_slices(w.shape):
            block = w[rows]
            signs = block >= 0
            block.copy_(torch.where(signs, target, -target))
            flip_count.add_(torch.count_nonzero(signs != (block >= 0)))
        optimizer.state.pop(w, None)

    quantiles = (0.0, 0.1, 0.5, 0.9, 1.0)
    pre = torch.cat(before)
    post = torch.repeat_interleave(target_values.float(), target_values.new_tensor(
        [sample.numel() for sample in before], dtype=torch.long), output_size=pre.numel())
    q = pre.new_tensor(quantiles)
    flips = int(flip_count)
    if flips:
        raise RuntimeError(f"LBA projection changed {flips} binary signs")
    return dict(tokens=tokens, tau=tau, mode=mode, tensors_amputated=len(latents), flip_count=flips,
                quantile_sample_size=pre.numel(), quantile_sample_stride=stride,
                pre_abs_quantiles=dict(zip(map(str, quantiles), torch.quantile(pre, q).tolist())),
                post_abs_quantiles=dict(zip(map(str, quantiles), torch.quantile(post, q).tolist())))


def apply_quarot_r1(teacher, *, inplace=True, wrap_final_norm=True, include_v_o_head_hadamard=False):
    """Align the teacher's residual stream to the Qwen3 QuaRot basis."""
    from .quarot_q10 import rotate_qwen3_residual

    return rotate_qwen3_residual(
        teacher, inplace=inplace, wrap_final_norm=wrap_final_norm,
        include_v_o_head_hadamard=include_v_o_head_hadamard,
    )


def layer_wave_windows(num_layers, layer_wave, wave_window_frac):
    """Return the normalized activation windows in decoder layer order."""
    if layer_wave not in ("top_down", "bottom_up"):
        raise ValueError(f"Unknown layer wave direction: {layer_wave}")
    width = min(1.0, max(1e-4, wave_window_frac))
    ranks = range(num_layers - 1, -1, -1) if layer_wave == "top_down" else range(num_layers)
    windows = []
    for rank in ranks:
        start = (rank / max(1, num_layers - 1)) * (1.0 - width)
        windows.append((start, start + width))
    return windows


def compute_layer_wave_alphas(num_layers, tokens_seen, wave_finish_tokens, layer_wave, wave_window_frac=0.25):
    """Return token-scheduled blend coefficients in decoder layer order."""
    if layer_wave == "none":
        return (1.0,) * num_layers
    windows = layer_wave_windows(num_layers, layer_wave, wave_window_frac)
    if tokens_seen >= wave_finish_tokens:
        return (1.0,) * num_layers

    p = max(0.0, tokens_seen / wave_finish_tokens)
    alphas = []
    for start, end in windows:
        if p <= start:
            alpha = 0.0
        elif p >= end:
            alpha = 1.0
        else:
            alpha = (p - start) / (end - start)
        alphas.append(alpha)
    return tuple(alphas)


def set_layer_temp(layer, temperature, *, hard=False):
    """Set progressive sharpness before the forward and its checkpoint replays."""
    for module in quantized_modules(layer):
        if module.mode == "prog_dualscale" and module.phase == "progressive":
            module.set_prog_t(temperature)
            if hard:
                module.enter_hard_phase()


def unpack_q10_signs(packed, out_features, in_features):
    """Expand little-endian Q1_0 bytes into grouped int8 signs."""
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(-1) >> shifts).bitwise_and_(1)
    return bits.to(torch.int8).mul_(2).sub_(1).reshape(out_features, in_features // GROUP_SIZE, GROUP_SIZE)


def _normalize_zasp_magnitudes(magnitudes):
    magnitudes.div_(magnitudes.mean(-1, keepdim=True))
    # An off-by-one-ULP mean can move an FP32 scale across an FP16 rounding boundary.
    # Correct those groups in units of 2**-17 so the FP32 sum is exactly 128.
    off_unit = magnitudes.mean(-1) != 1.0
    units_per_value = 1 << 17
    units = magnitudes[off_unit].mul_(units_per_value).round_().clamp_min_(1)
    residual = GROUP_SIZE * units_per_value - units.sum(-1, keepdim=True, dtype=torch.float64)
    largest = units.argmax(-1, keepdim=True)
    units.scatter_add_(-1, largest, residual.to(units.dtype))
    magnitudes[off_unit] = units.div_(units_per_value)


@torch.no_grad()
def init_from_zasp_checkpoint(student, ckpt_path, *, load_vocab=True):
    """Initialize a prepared student from packed ZASP Q1_0 weights."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a ZASP checkpoint dictionary")
    paths = list(body_paths(student))
    body_count = len(paths)
    vocab_path = "model.embed_tokens"
    loaded_vocab = (load_vocab and f"{vocab_path}.weight" in state
                    and isinstance(student.get_submodule(vocab_path), Q10Linear))
    if loaded_vocab:
        paths.append(vocab_path)

    entries = []
    for path in paths:
        key = f"{path}.weight"
        if key not in state:
            raise ValueError(f"Missing ZASP checkpoint weight {key}")
        module = student.get_submodule(path)
        if not isinstance(module, Q10Linear):
            raise ValueError(f"Expected a Q1_0 student projection at {path}")
        if module.lowrank_ranks is not None:
            raise ValueError("ZASP initialization requires writable dense latents or signs")
        entry = state[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Expected ZASP tensors s and b for {key}")
        scales, packed = entry.get("s"), entry.get("b")
        if (not isinstance(scales, torch.Tensor) or scales.shape != module.s0.shape
                or scales.dtype not in (torch.float16, torch.float32)):
            raise ValueError(f"Invalid ZASP scales for {key}: expected FP16 or FP32 with shape {tuple(module.s0.shape)}")
        row_bytes = module.in_features // 8
        if (not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8
                or packed.shape != (module.out_features * row_bytes,)):
            raise ValueError(f"Invalid ZASP signs for {key}: expected {module.out_features * row_bytes} uint8 bytes")
        entries.append((module, scales, packed.view(module.out_features, row_bytes)))

    changed, weights = 0, 0
    for index, (module, scales, packed) in enumerate(entries):
        module.s0.copy_(scales.float().clamp_min(1e-6))
        module.phi.zero_()
        source = module.source()
        is_body = index < body_count
        changed_module = source.new_zeros((), dtype=torch.long)
        for rows in _row_slices(source.shape):
            signs = unpack_q10_signs(packed[rows].to(source.device), rows.stop - rows.start, module.in_features)
            target = source[rows]
            if is_body:
                changed_module.add_(((target >= 0) != (signs > 0)).sum())
            if target.is_floating_point():
                target.abs_().clamp_min_(1e-3)
                if module.mode == "prog_dualscale":
                    _normalize_zasp_magnitudes(target)
                target.mul_(signs)
                if module.mode == "hard_ste":
                    target.clamp_(-module.lat_clip, module.lat_clip)
            else:
                target.copy_(signs)
        if module.mode == "bop2":
            module.initial_signs.copy_(module.signs)
        if is_body:
            changed += changed_module.item()
            weights += source.numel()
    return dict(loaded_modules=len(entries), loaded_vocab=loaded_vocab,
                body_flip_frac_vs_init=changed / weights if weights else 0.0)


@torch.no_grad()
def transplant_bonsai(student, gguf_path, *, signs=False, scales=False):
    """Copy selected Q1_0 blocks and FP32 norms from the Bonsai GGUF."""
    if not (signs or scales):
        return
    if signs and any(m.lowrank_ranks is not None for m in quantized_modules(student)):
        raise ValueError("Bonsai sign transplantation requires writable dense latents or signs")
    metadata, infos, data_start = read_gguf_metadata_and_tensors(gguf_path)
    if metadata.get("general.architecture") != "qwen3":
        raise ValueError("Expected a Qwen3 GGUF")
    config = copy.deepcopy(student.config)
    config.vocab_size = infos["token_embd.weight"].shape[0]
    with torch.device("meta"):
        reference = type(student)(config)
    mapping = bonsai_17b_mapping(infos, reference)
    with Path(gguf_path).open("rb") as f:
        for name, hf in mapping.items():
            module = student.get_submodule(hf.removesuffix(".weight"))
            info = infos[name]
            if isinstance(module, MultiplicativeRMSNorm) and scales:
                module.base_weight.copy_(dequantize_gguf_tensor(f, data_start, info))
                module.log_gain.zero_()
            if not isinstance(module, Q10Linear):
                continue
            if module.in_features != info.shape[1] or module.out_features > info.shape[0]:
                raise ValueError(f"Student dimensions do not match {name}")
            module.phi.zero_()
            target_scales = module.s0.view(-1)
            target_source = module.source().view(-1, GROUP_SIZE) if signs else None
            offset = 0
            for group_scales, group_signs in iter_q10_blocks(f, data_start, info):
                end = min(offset + len(group_scales), len(target_scales))
                count = end - offset
                if scales:
                    target_scales[offset:end].copy_(torch.from_numpy(group_scales[:count]))
                if signs:
                    source = target_source[offset:end]
                    block_signs = torch.from_numpy(group_signs[:count]).to(source.device)
                    if source.is_floating_point():
                        source.abs_().clamp_min_(1e-3).mul_(block_signs)
                    else:
                        source.copy_(block_signs)
                if end == len(target_scales):
                    break
                offset = end
            if signs and module.mode == "bop2":
                module.initial_signs.copy_(module.signs)


def _gptq_inverse_factor(hessian, damp):
    """Return the upper Cholesky factor used for GPTQ error feedback."""
    diagonal = hessian.diagonal()
    mean = diagonal.mean()
    mean = torch.where(mean > 0, mean, 1.0)
    applied = 0.0
    for _ in range(8):
        diagonal.add_(mean * (damp - applied))
        try:
            chol = torch.linalg.cholesky(hessian)
            return torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)
        except torch.linalg.LinAlgError:
            applied, damp = damp, max(damp * 10, 1e-6)
    raise RuntimeError("Could not factor the GPTQ Hessian after increasing damping")


def _gptq_projection(module, weight, factor):
    if module.lowrank_ranks is not None:
        raise ValueError("GPTQ initialization requires writable dense latents or signs")
    # Columns are contiguous for the sequential updates. Keep each processed
    # column's pre-quantization value for the latent initialization.
    work = weight.T.to(torch.float32, memory_format=torch.contiguous_format, copy=True)
    group_scales = module.s0.T
    for group, start in enumerate(range(0, module.in_features, GROUP_SIZE)):
        end = start + GROUP_SIZE
        scale = group_scales[group]
        scale.copy_(work[start:end].abs().mean(0).clamp_min_(1e-6))
        errors = torch.empty_like(work[start:end])
        for column in range(start, end):
            value = work[column]
            error = errors[column - start]
            error.copy_(value).addcmul_(scale, sign_nz(value), value=-1).div_(factor[column, column])
            work[column + 1:end].addcmul_(factor[column, column + 1:end, None], error[None, :], value=-1)
        if end < module.in_features:
            work[end:].addmm_(factor[start:end, end:].T, errors, alpha=-1)

    module.phi.zero_()
    changed = torch.zeros((), dtype=torch.long, device=weight.device)
    source = module.source()
    for rows in _row_slices(weight.shape):
        updated = work.T[rows].unflatten(1, (-1, GROUP_SIZE))
        signs = sign_nz(updated, dtype=torch.int8)
        changed.add_(((signs.flatten(1) > 0) != (weight[rows] >= 0)).sum())
        if source.is_floating_point():
            latent = source[rows]
            torch.div(updated, module.s0[rows, :, None], out=latent)
            latent.clamp_(-module.lat_clip, module.lat_clip)
            latent.masked_fill_(latent == 0, min(1e-6, module.lat_clip))
            latent.abs_().mul_(signs)
            if module.mode == "prog_dualscale":
                # Set the analytical factor to one so s0 carries the GPTQ scale.
                latent.div_(latent.abs().mean(-1, keepdim=True))
        else:
            source[rows].copy_(signs)
    if module.mode == "bop2":
        module.initial_signs.copy_(module.signs)
    return changed


@torch.no_grad()
def init_gptq_q10(student, teacher, calib_windows, device, damp=0.05):
    """Initialize body projections with sink-safe GPTQ using teacher activations."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    if not (math.isfinite(damp) and damp >= 0):
        raise ValueError("GPTQ damping must be finite and nonnegative")
    if calib_windows.ndim != 2 or not len(calib_windows) or calib_windows.size(1) < 2:
        raise ValueError("GPTQ requires calibration sequences with at least two positions")
    decoder = teacher.model
    hidden = decoder.embed_tokens(calib_windows.to(device))
    position_ids = torch.arange(hidden.size(1), device=device).unsqueeze(0)
    layer_types = decoder.config.layer_types
    mask_builders = {"full_attention": create_causal_mask,
                     "sliding_attention": create_sliding_window_causal_mask}
    masks = {kind: mask_builders[kind](config=decoder.config, inputs_embeds=hidden[:1], attention_mask=None,
                                      past_key_values=None, position_ids=position_ids)
             for kind in set(layer_types)}
    position_embeddings = decoder.rotary_emb(hidden, position_ids)
    sample_count = hidden.size(0) * (hidden.size(1) - 1)
    changed = torch.zeros((), dtype=torch.long, device=device)
    weights = 0

    # Q/K/V share the normalized attention input, and gate/up share the
    # normalized MLP input. The output and down projections each have their own.
    shared_inputs = (("attn_q", "attn_k", "attn_v"), ("attn_output",),
                     ("ffn_gate", "ffn_up"), ("ffn_down",))
    student_layers = student.model.layers
    for index, (teacher_layer, student_layer) in enumerate(zip(decoder.layers, student_layers, strict=True)):
        hessians = {}

        def accumulate(projection, args):
            x = args[0][:, 1:].reshape(-1, projection.in_features).float()
            hessians[projection].addmm_(x.T, x)

        with ExitStack() as hooks:
            for names in shared_inputs:
                projection = teacher_layer.get_submodule(PROJECTIONS[names[0]])
                hessians[projection] = torch.zeros((projection.in_features, projection.in_features),
                                                   device=device, dtype=torch.float32)
                hooks.enter_context(projection.register_forward_pre_hook(accumulate))
            for part in hidden.split(4):
                part.copy_(teacher_layer(part, attention_mask=masks[layer_types[index]], position_ids=position_ids,
                                         position_embeddings=position_embeddings, use_cache=False))

        for names in shared_inputs:
            projection = teacher_layer.get_submodule(PROJECTIONS[names[0]])
            factor = _gptq_inverse_factor(hessians.pop(projection).div_(sample_count), damp)
            for name in names:
                path = PROJECTIONS[name]
                weight = teacher_layer.get_submodule(path).weight
                changed.add_(_gptq_projection(student_layer.get_submodule(path), weight, factor))
                weights += weight.numel()
            del factor
    return int(changed) / weights


def _muon_polar(matrix, norm):
    """Five quintic Newton-Schulz steps on a wide BF16 matrix."""
    x = (matrix / norm).to(torch.bfloat16)
    for _ in range(5):
        gram = x @ x.T
        polynomial = torch.addmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.addmm(x, polynomial, x, beta=3.4445)
    return x


@torch.no_grad()
def renorm_group_rms_(latent, target):
    """Scale each Q1_0 group by a positive number, keeping its signed margins."""
    tiny = torch.finfo(latent.dtype).tiny
    for rows in _row_slices(latent.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
        groups = latent[rows]
        rms = torch.linalg.vector_norm(groups, dim=-1, keepdim=True) / math.sqrt(GROUP_SIZE)
        factor = torch.where(rms > tiny, target / rms.clamp_min(tiny), 1.0)
        groups.mul_(factor)


@torch.no_grad()
def _muon_ns_step(param, grad, state, *, lr, weight_decay, beta, rms_scale, depth_multiplier):
    """Use an FP32 Nesterov lookahead and keep persistent EMA in BF16."""
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(param, dtype=torch.bfloat16)
    momentum = state["exp_avg"]
    state["step"] = state.get("step", 0) + 1
    out_features = param.size(0)
    in_features = param.numel() // out_features
    tall = out_features > in_features
    shape = (in_features, out_features) if tall else (out_features, in_features)
    matrix = torch.empty(shape, dtype=torch.bfloat16, device=param.device)
    for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
        gradient = grad[rows].float()
        ema = momentum[rows].float().lerp_(gradient, 1 - beta)
        momentum[rows].copy_(ema)
        lookahead = gradient.add_(ema, alpha=beta).flatten(1)
        if tall:
            matrix[:, rows].copy_(lookahead.T)
        else:
            matrix[rows].copy_(lookahead)
    norm = torch.linalg.vector_norm(matrix, dtype=torch.float32)
    direction = _muon_polar(matrix, norm.clamp_min(1e-30))
    direction_rms = torch.linalg.vector_norm(direction, dtype=torch.float32) / math.sqrt(param.numel())
    target_rms = lr * rms_scale * math.sqrt(max(1.0, out_features / in_features)) * depth_multiplier
    scale = target_rms / direction_rms.clamp_min(1e-30)
    direction = direction.T if tall else direction
    if weight_decay:
        param.mul_(1 - lr * weight_decay)
    for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
        update = direction[rows].float().reshape_as(param[rows])
        param[rows].sub_(update.mul_(scale))


def _leading_svd(matrix):
    """Fixed random sketch, one power iteration, and a rank-64 Rayleigh-Ritz SVD."""
    generator = torch.Generator(device=matrix.device).manual_seed(0)
    sketch = torch.randn(matrix.size(1), _SPECTRAL_RANK, device=matrix.device,
                         dtype=matrix.dtype, generator=generator)
    basis = torch.linalg.qr((matrix @ sketch).float()).Q
    basis = torch.linalg.qr((matrix @ (matrix.T @ basis.to(matrix.dtype))).float()).Q
    projected = (basis.T.to(matrix.dtype) @ matrix).float()
    right, triangular = torch.linalg.qr(projected.T)
    rotation, sigma, vh = torch.linalg.svd(triangular.T, full_matrices=False)
    return basis @ rotation, sigma, vh @ right.T


def _spectral_direction(momentum, delta, state, *, beta_nu, noise_scale, diagnostics):
    """Estimate directional variance in descending singular-value order.

    Large projections use a rank-64 correction to the Newton-Schulz polynomial.
    The estimated leading directions receive their filtered singular gains.
    The orthogonal complement keeps the plain Muon gains. EMA entries track
    singular-value ranks as the singular basis moves between steps.
    """
    transposed = momentum.size(0) > momentum.size(1)
    matrix = momentum.T if transposed else momentum
    exact = matrix.size(0) <= _SPECTRAL_EXACT_DIM
    filter_noise = noise_scale > 0 and (delta is not None or "noise_var" in state)
    if exact or filter_noise:
        u, sigma, vh = torch.linalg.svd(matrix.float(), full_matrices=False) if exact else _leading_svd(matrix)
        weights = (sigma > 0).float()
        if filter_noise:
            if delta is not None:
                noise = delta.T if transposed else delta
                projected = noise.float() @ vh.T if exact else (noise @ vh.T.to(noise.dtype)).float()
                sample = (u * projected).sum(0).square_()
                if "noise_var" not in state:
                    state.update(noise_var=torch.zeros_like(sample), noise_steps=0)
                state["noise_var"].lerp_(sample, 1 - beta_nu)
                state["noise_steps"] += 1
            std = (state["noise_var"] * (noise_scale / (1 - beta_nu ** state["noise_steps"]))).sqrt_()
            # Rescale before squaring so the epsilon floor guards only the
            # zero-energy case and does not set an absolute gradient scale.
            scale = torch.maximum(sigma, std)
            scale = torch.where(scale > 0, scale, 1e-8)
            signal = sigma / scale
            energy = torch.hypot(signal, std / scale)
            weights = signal / energy.clamp_min_(1e-8)
    if exact:
        direction = (u * weights) @ vh
    else:
        norm = torch.linalg.vector_norm(matrix, dtype=torch.float32).clamp_min_(1e-30)
        direction = _muon_polar(matrix, norm)
        if filter_noise:
            # Apply the difference from the plain Muon polynomial only along
            # the sampled directions. A weight of one leaves Muon unchanged.
            gain = sigma / norm
            for _ in range(5):
                squared = gain.square()
                gain = gain * (3.4445 + squared * (-4.7750 + 2.0315 * squared))
            correction = (weights - 1) * gain
            direction.addmm_((u * correction).to(direction.dtype), vh.to(direction.dtype))

    stats = None
    if diagnostics:
        energy = torch.linalg.vector_norm(direction, dtype=torch.float32).square_()
        if exact:
            fourth_moment = weights.pow(4).sum()
        else:
            # Hutchinson estimate of tr((D D^T)^2) from 32 Rademacher probes.
            generator = torch.Generator(device=matrix.device).manual_seed(1)
            probes = torch.empty(matrix.size(0), 32, dtype=direction.dtype, device=matrix.device)
            probes.bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            fourth_moment = (direction @ (direction.T @ probes)).float().square_().sum() / probes.size(1)
        rank = (energy.square() / fourth_moment.clamp_min(1e-30)).clamp_max_(matrix.size(0))
        quantiles = (torch.quantile(weights, weights.new_tensor([0.5, 0.9]))
                     if exact or filter_noise else energy.new_ones(2))
        stats = torch.cat((quantiles, rank.view(1)))
    return (direction.T if transposed else direction), stats


def _split_gradient_noise(grad, first, fraction):
    """Scale the half-mean difference to the variance of the full mean.

    Each backward already contributes its sequence-weighted part of the full
    mean. With fraction p in the first half, sqrt(p(1-p)) * (G1 - G2)
    equals (first - p * grad) / sqrt(p(1-p)), including for uneven halves.
    """
    scale = 1 / math.sqrt(fraction * (1 - fraction))
    if first is None:
        first = torch.zeros_like(grad, dtype=torch.bfloat16)
    for rows in _row_slices(grad.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
        expected_first = (grad[rows] * fraction).to(torch.bfloat16)
        first[rows].copy_(first[rows].float().sub_(expected_first).mul_(scale))
    return first


class _FactoredAdamW(torch.optim.Optimizer):
    """AdamW with BF16 momentum and optional factored variance for FP32 latents."""

    def __init__(self, groups, *, fused, beta2, lowrank_params=None, spectral_params=None, lat_opt="factored_adamw",
                 spectral_beta_nu=0.9, spectral_noise_scale=1.0,
                 spectral_rms_match="adamw_online", spectral_fixed_rms=0.015,
                 muon_rms_scale=1.0, muon_depth_mult=1.0):
        if not 0 < beta2 < 1:
            raise ValueError("AdamW beta2 must be in (0, 1)")
        for group in groups:
            if group["lr"] < 0 or group["weight_decay"] < 0:
                raise ValueError("AdamW learning rates and weight decay must be nonnegative")
        super().__init__(groups, dict(betas=(0.9, beta2), eps=1e-8, fused=fused, foreach=False))
        self.lowrank_params = lowrank_params or {}
        self.lat_opt = lat_opt
        self.spectral_params = spectral_params or {}
        self.spectral_diagnostics = {}
        self.muon_rms_scale = muon_rms_scale
        self.muon_depth_mult = muon_depth_mult
        self.spectral_settings = dict(lat_opt=lat_opt, spectral_beta_nu=spectral_beta_nu,
                                      spectral_noise_scale=spectral_noise_scale,
                                      spectral_rms_match=spectral_rms_match,
                                      spectral_fixed_rms=spectral_fixed_rms)

    def _step_latent(self, param, group, *, spectral=False, delta=None, probe=None):
        grad = param.grad
        beta1, beta2 = group["betas"]
        unfactored = self.lat_opt == "adamw_bf16"
        state = self.state[param]
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(param, dtype=torch.bfloat16))
            if unfactored:
                state["exp_avg_sq"] = torch.zeros_like(state["exp_avg"])
            else:
                state.update(v_row=param.new_zeros(param.shape[0]), v_col=param.new_zeros(param.shape[1:]))
        state["step"] += 1
        step = state["step"]
        online = spectral and self.spectral_settings["spectral_rms_match"] == "adamw_online"
        if not spectral or online:
            variance_correction = math.sqrt(1 - beta2 ** step)
        if not unfactored and (not spectral or online):
            v_row, v_col = state["v_row"], state["v_col"]
            v_col.mul_(beta2)
            for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
                squared = grad[rows].square()
                v_row[rows].lerp_(squared.mean(dim=(1, 2)), 1 - beta2)
                v_col.add_(squared.sum(dim=0), alpha=(1 - beta2) / len(param))
                del squared

            # Row and column means reconstruct a rank-one estimate of E[g²].
            row_factor = v_row / v_row.mean().clamp_min_(torch.finfo(v_row.dtype).tiny)
        lr = group["lr"]
        step_size = lr / (1 - beta1 ** step)
        if group["weight_decay"]:
            param.mul_(1 - lr * group["weight_decay"])
        if online:
            adamw_sum_squares = param.new_zeros(())
        for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
            stored = state["exp_avg"][rows]
            # Round the persistent momentum after computing the FP32 update.
            grad_rows = grad[rows].float()
            momentum = stored.float().lerp_(grad_rows, 1 - beta1)
            stored.copy_(momentum)
            if not spectral or online:
                if unfactored:
                    stored_v = state["exp_avg_sq"][rows]
                    variance = stored_v.float().lerp_(grad_rows.square(), 1 - beta2)
                    stored_v.copy_(variance)
                else:
                    variance = row_factor[rows, None, None] * v_col
                denom = variance.sqrt_().div_(variance_correction).add_(group["eps"])
                if online:
                    adamw_sum_squares.add_(momentum.div_(denom).square_().sum())
                else:
                    param[rows].addcdiv_(momentum, denom, value=-step_size)
                del denom
            del momentum
        if not spectral:
            return
        target_rms = ((adamw_sum_squares / param.numel()).sqrt_() * step_size if online
                      else param.new_tensor(self.spectral_settings["spectral_fixed_rms"] * (lr / 0.015)))
        direction, stats = _spectral_direction(
            state["exp_avg"].flatten(1), delta.flatten(1) if delta is not None else None, state,
            beta_nu=self.spectral_settings["spectral_beta_nu"],
            noise_scale=self.spectral_settings["spectral_noise_scale"] if self.lat_opt == "spectral_repro" else 0.0,
            diagnostics=probe is not None)
        rms = torch.linalg.vector_norm(direction, dtype=torch.float32) / math.sqrt(param.numel())
        scale = target_rms / rms.clamp_min(1e-30)
        direction = direction.view(param.shape)
        for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
            param[rows].sub_(direction[rows].float().mul_(scale))
        if stats is not None:
            self.spectral_diagnostics[probe] = torch.cat((stats, (rms * scale).view(1)))

    @torch.no_grad()
    def step(self, closure=None, *, split_gradients=None, split_fraction=None, spectral_probes=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.spectral_diagnostics.clear()
        for group in self.param_groups:
            params, grads, means, variances, steps = [], [], [], [], []
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("AdamW requires dense gradients")
                if (module := self.lowrank_params.get(param)) is not None:
                    state = self.state[param]
                    if not state:
                        state.update(step=torch.zeros(len(module.lowrank_ranks), dtype=torch.float32),
                                     exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param))
                    # Each block has its own AdamW age. Inactive blocks receive
                    # neither moment updates nor decoupled weight decay.
                    for i, block in enumerate(_rank_blocks(module._active_ranks())):
                        params.append(param[:, block])
                        grads.append(param.grad[:, block])
                        means.append(state["exp_avg"][:, block])
                        variances.append(state["exp_avg_sq"][:, block])
                        steps.append(state["step"][i])
                    continue
                if param.ndim == 3:
                    name = self.spectral_params.get(param)
                    if name is not None and self.lat_opt == "muon_ns":
                        layer = int(name.split(".")[2])
                        _muon_ns_step(
                            param, param.grad, self.state[param], lr=group["lr"],
                            weight_decay=group["weight_decay"], beta=group["betas"][0],
                            rms_scale=self.muon_rms_scale,
                            depth_multiplier=self.muon_depth_mult if layer >= 14 else 1.0,
                        )
                    elif name is not None:
                        delta = (_split_gradient_noise(param.grad, split_gradients.pop(param, None), split_fraction)
                                 if split_fraction is not None else None)
                        self._step_latent(param, group, spectral=True, delta=delta,
                                          probe=name if spectral_probes and name in spectral_probes else None)
                        del delta
                    else:
                        self._step_latent(param, group)
                    continue
                state = self.state[param]
                if not state:
                    state.update(step=torch.zeros((), dtype=torch.float32,
                                                  device=param.device if group["fused"] else "cpu"),
                                 exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param))
                params.append(param)
                grads.append(param.grad)
                means.append(state["exp_avg"])
                variances.append(state["exp_avg_sq"])
                steps.append(state["step"])
            if params:
                beta1, beta2 = group["betas"]
                adamw(params, grads, means, variances, [], steps, foreach=False, fused=group["fused"],
                      amsgrad=False, beta1=beta1, beta2=beta2, lr=group["lr"],
                      weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)
        return loss

    def state_dict(self):
        checkpoint = super().state_dict()
        if self.spectral_params:
            checkpoint["spectral_settings"] = self.spectral_settings.copy()
        return checkpoint

    def load_state_dict(self, state_dict):
        if "spectral_settings" in state_dict and state_dict["spectral_settings"] != self.spectral_settings:
            raise ValueError("Checkpoint spectral optimizer settings do not match the current optimizer")
        # The base loader casts tensors to the parameter dtype. Load latent state
        # separately to avoid materializing full FP32 copies of BF16 momentum.
        saved = state_dict["state"].copy()
        latent_states = {}
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for param, key in zip(group["params"], saved_group["params"]):
                if param.ndim == 3 and saved.get(key):
                    latent_states[param] = saved.pop(key)
        super().load_state_dict({**state_dict, "state": saved})
        for param, state in latent_states.items():
            restored = dict(step=int(state.get("step", 0)),
                            exp_avg=state["exp_avg"].to(param.device, torch.bfloat16))
            self.state[param] = restored
            if self.lat_opt == "muon_ns":
                continue
            if self.lat_opt == "adamw_bf16":
                if "exp_avg_sq" in state:
                    restored["exp_avg_sq"] = state["exp_avg_sq"].to(param.device, torch.bfloat16)
                else:
                    v_row, v_col = state["v_row"].to(param), state["v_col"].to(param)
                    row_factor = v_row / v_row.mean().clamp_min_(torch.finfo(v_row.dtype).tiny)
                    variance = torch.empty_like(restored["exp_avg"])
                    for rows in _row_slices(param.shape, max_elements=_OPTIMIZER_CHUNK_ELEMENTS):
                        variance[rows] = row_factor[rows, None, None] * v_col
                    restored["exp_avg_sq"] = variance
                continue
            if "exp_avg_sq" in state:
                variance = state["exp_avg_sq"]
                v_row, v_col = variance.mean(dim=(1, 2)), variance.mean(dim=0)
            else:
                v_row, v_col = state["v_row"], state["v_col"]
            restored.update(v_row=v_row.to(param), v_col=v_col.to(param))
            if "noise_var" in state:
                self.state[param].update(noise_var=state["noise_var"].to(param),
                                         noise_steps=int(state["noise_steps"]))


def make_optimizer(student, *, lr, scale_lr, norm_lr, scale_wd=0.0, lat_wd=0.0, beta2=0.999,
                   lat_opt="factored_adamw", spectral_beta_nu=0.9, spectral_noise_scale=1.0,
                   spectral_rms_match="adamw_online", spectral_fixed_rms=0.015, lowrank_lr=None,
                   pgd_parameter_entries=None, muon_rms_scale=1.0, muon_depth_mult=1.0):
    if not (math.isfinite(lat_wd) and lat_wd >= 0.0):
        raise ValueError("Latent weight decay must be finite and nonnegative")
    if lat_opt not in LAT_OPTIMIZERS or spectral_rms_match not in ("adamw_online", "fixed"):
        raise ValueError("Invalid latent optimizer or spectral RMS matching mode")
    if not 0 <= spectral_beta_nu < 1 or not 0 <= spectral_noise_scale < math.inf:
        raise ValueError("Spectral beta must be in [0, 1) and noise scale must be finite and nonnegative")
    if not 0 < spectral_fixed_rms < math.inf:
        raise ValueError("Fixed spectral RMS must be finite and positive")
    weights = quantized_modules(student)
    groups = [dict(params=[m.phi for m in weights], lr=scale_lr, weight_decay=scale_wd),
              dict(params=[m.log_gain for m in student.modules() if isinstance(m, MultiplicativeRMSNorm)],
                   lr=norm_lr, weight_decay=0.0)]
    latents = [m.w_lat for m in weights if hasattr(m, "w_lat")]
    lowrank_params = {p: m for m in weights if m.lowrank_ranks is not None for p in (m.lat_u, m.lat_v)}
    if lowrank_params:
        lowrank_lr = lr if lowrank_lr is None else lowrank_lr
        if not 0 <= lowrank_lr < math.inf:
            raise ValueError("Low-rank learning rate must be finite and nonnegative")
        # Stage slices are strided. Use the single-tensor AdamW kernel.
        groups.append(dict(params=list(lowrank_params), lr=lowrank_lr, weight_decay=lat_wd, fused=False))
    fused = groups[0]["params"][0].is_cuda
    spectral_params = {}
    if lat_opt in SPECTRAL_LAT_OPTIMIZERS:
        spectral_params = {module.w_lat: name for name, module in student.named_modules()
                           if isinstance(module, Q10Linear) and not isinstance(module, Q10TiedVocab)
                           and hasattr(module, "w_lat") and module.w_lat.ndim == 3}
        if not spectral_params:
            raise ValueError("Spectral optimizers require Q10Linear body latents")
    if latents:
        groups.append(dict(params=latents, lr=lr, weight_decay=lat_wd))
    if pgd_parameter_entries is not None:
        stage_groups = []
        for group in groups:
            by_entry = {}
            for param in group["params"]:
                entry = pgd_parameter_entries[param]
                by_entry.setdefault(entry, []).append(param)
            stage_groups.extend(dict(group, params=params, pgd_entry_tokens=entry)
                                for entry, params in sorted(by_entry.items()))
        groups = stage_groups
    if latents or lowrank_params:
        return _FactoredAdamW(groups, fused=fused, beta2=beta2, spectral_params=spectral_params,
                             lowrank_params=lowrank_params,
                             lat_opt=lat_opt, spectral_beta_nu=spectral_beta_nu,
                             spectral_noise_scale=spectral_noise_scale, spectral_rms_match=spectral_rms_match,
                             spectral_fixed_rms=spectral_fixed_rms,
                             muon_rms_scale=muon_rms_scale, muon_depth_mult=muon_depth_mult)
    return torch.optim.AdamW(groups, fused=fused, foreach=False)


def q10_byte_census(model):
    body = sum(module.out_features * module.in_features
               for module in (model.get_submodule(path) for path in body_paths(model)))
    head = model.lm_head
    if isinstance(head, Q10TiedVocab):
        vocab = head.source().numel() // GROUP_SIZE * BLOCK_BYTES
    else:
        vocab = head.weight.numel() * head.weight.element_size()
    census = dict(body_signs_bytes=body // 8, body_scales_bytes=body // GROUP_SIZE * 2,
                  vocab_bytes=vocab, norm_bytes=sum(model.get_submodule(path).base_weight.numel() * 4
                                                   for path in norm_paths(model)))
    return {**census, "total_bytes": sum(census.values())}


def sink_kl(student_logits, teacher_logits, *, vocab_size=None, chunk_positions=128):
    """FP32 KL(teacher || student), summed over t >= 1 and averaged over sequences."""
    if vocab_size is None:
        vocab_size = min(student_logits.size(-1), teacher_logits.size(-1))
    student = student_logits[:, 1:, :vocab_size].reshape(-1, vocab_size)
    teacher = teacher_logits[:, 1:, :vocab_size].reshape(-1, vocab_size)
    total = student.new_zeros((), dtype=torch.float32)
    for s, t in zip(student.split(chunk_positions), teacher.split(chunk_positions), strict=True):
        total = total + F.kl_div(s.float().log_softmax(-1), t.float().softmax(-1), reduction="sum")
    return total / student_logits.size(0)


class _ProjectedKL(torch.autograd.Function):
    """Recompute position chunks in backward to avoid saving vocabulary logits."""

    @staticmethod
    def forward(ctx, hidden, weight, teacher_hidden, teacher_weight, sequences, chunk_positions, temperature=1.0):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Teacher temperature must be finite and positive")
        kl = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, len(hidden), chunk_positions):
            rows = slice(start, start + chunk_positions)
            log_q = (F.linear(hidden[rows], weight).float() / temperature).log_softmax(-1)
            p = (F.linear(teacher_hidden[rows], teacher_weight).float() / temperature).softmax(-1)
            kl += F.kl_div(log_q, p, reduction="sum") * temperature**2
            del log_q, p
        ctx.save_for_backward(hidden, weight, teacher_hidden, teacher_weight)
        ctx.sequences, ctx.chunk_positions, ctx.temperature = sequences, chunk_positions, float(temperature)
        return kl / sequences

    @staticmethod
    def backward(ctx, grad_kl):
        hidden, weight, teacher_hidden, teacher_weight = ctx.saved_tensors
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        # A full FP32 accumulator for a BF16 head would cost twice the head's
        # storage. Save row-wise softmax statistics and recompute vocabulary
        # tiles for a single native-precision weight GEMM per tile instead.
        tile_weight = need_weight and weight.dtype in (torch.bfloat16, torch.float16)
        grad_weight = torch.zeros_like(weight) if need_weight and not tile_weight else None
        if tile_weight:
            stats = hidden.new_empty((5, len(hidden), 1), dtype=torch.float32)
            s_max, log_q_max, t_max, p_max, p_mass = stats.unbind()
        gain = grad_kl * ctx.temperature / ctx.sequences
        for start in range(0, len(hidden), ctx.chunk_positions):
            rows = slice(start, start + ctx.chunk_positions)
            s = F.linear(hidden[rows], weight).float().div_(ctx.temperature)
            log_q = s.log_softmax(-1)
            if tile_weight:
                s_max[rows] = s.amax(-1, keepdim=True)
                log_q_max[rows] = log_q.amax(-1, keepdim=True)
            del s
            t = F.linear(teacher_hidden[rows], teacher_weight).float().div_(ctx.temperature)
            p = t.softmax(-1)
            if tile_weight:
                t_max[rows] = t.amax(-1, keepdim=True)
                p_max[rows] = p.amax(-1, keepdim=True)
            del t
            mass = p.mul_(gain).sum(-1, keepdim=True)
            if tile_weight:
                p_mass[rows] = mass
            grad_logits = log_q.exp_().mul_(mass).sub_(p).to(hidden.dtype)
            if need_hidden:
                grad_hidden[rows] = grad_logits @ weight
            if grad_weight is not None:
                grad_weight.addmm_(grad_logits.T, hidden[rows])
            del log_q, p, grad_logits

        if tile_weight:
            grad_weight = torch.empty_like(weight, memory_format=torch.contiguous_format)
            # The FP32 scratch here scales with positions times tile width.
            for rows in _row_slices((len(weight), max(1, len(hidden))), max_elements=_KL_TILE_ELEMENTS):
                s = F.linear(hidden, weight[rows]).float().div_(ctx.temperature).sub_(s_max).add_(log_q_max).exp_()
                p = F.linear(teacher_hidden, teacher_weight[rows]).float().div_(ctx.temperature).sub_(t_max).exp_().mul_(p_max)
                grad_logits = s.mul_(p_mass).sub_(p.mul_(gain)).to(hidden.dtype)
                torch.mm(grad_logits.T, hidden, out=grad_weight[rows])
                del s, p, grad_logits
        return grad_hidden, grad_weight, None, None, None, None, None


@contextmanager
def shared_vocab(model):
    head = model.lm_head
    if not isinstance(head, Q10TiedVocab):
        yield
        return
    previous_reuse = head._reuse_weight
    previous_weight = head._cached_weight
    head._reuse_weight = True
    try:
        yield
    finally:
        head._reuse_weight = previous_reuse
        head._cached_weight = previous_weight


def final_hidden(model, ids):
    return model.model(input_ids=ids, use_cache=False).last_hidden_state


def head_weight(model, dtype):
    head = model.lm_head
    return head.weight_for(dtype) if isinstance(head, Q10TiedVocab) else head.weight


def _reverse_projected_kl(hidden, weight, teacher_hidden, teacher_weight, chunk_positions):
    from torch.utils.checkpoint import checkpoint

    def chunk(student_rows, student_weight, teacher_rows, reference_weight):
        log_q = F.linear(student_rows, student_weight).float().log_softmax(-1)
        with torch.no_grad():
            log_p = F.linear(teacher_rows, reference_weight).float().log_softmax(-1)
        return (log_q.exp() * (log_q - log_p)).sum()

    return sum(checkpoint(chunk, h, weight, t, teacher_weight, use_reentrant=False)
               for h, t in zip(hidden.split(chunk_positions), teacher_hidden.split(chunk_positions), strict=True))


def _projected_sink_kl(student, teacher, s, t, vocab_size, sequences, chunk_positions, temperature=1.0,
                       reverse_kl_weight=0.0):
    s = s[:, 1:].flatten(0, 1)
    t = t[:, 1:].flatten(0, 1)
    w = head_weight(student, s.dtype)[:vocab_size]
    if isinstance(student.lm_head, Q10TiedVocab):
        student.lm_head.observe_input(s)
    tw = teacher.lm_head.weight[:vocab_size]
    forward = _ProjectedKL.apply(s, w, t, tw, sequences, chunk_positions, temperature)
    if reverse_kl_weight == 0.0:
        return forward
    if temperature != 1.0:
        raise ValueError("Symmetric KL requires temperature 1")
    reverse = _reverse_projected_kl(s, w, t, tw, chunk_positions) / sequences
    return (1.0 - reverse_kl_weight) * forward + reverse_kl_weight * reverse


def _forward_with_decoder_states(backbone, ids):
    """Run Qwen3 and return the normalized output and all pre-norm decoder outputs."""
    norm_inputs = []

    def capture_norm_input(_norm, args):
        norm_inputs.append(args[0])

    # Transformers' Qwen3 replaces the last decoder output with the final RMSNorm output.
    with backbone.norm.register_forward_pre_hook(capture_norm_input):
        out = backbone(input_ids=ids, use_cache=False, output_hidden_states=True)
    last_decoder, = norm_inputs
    decoder_states = (*out.hidden_states[1:backbone.config.num_hidden_layers], last_decoder)
    return out.last_hidden_state, decoder_states


def _forward_with_attention(model, ids, layers, *, use_hidden_cos):
    attention = []

    def capture(_module, _args, output):
        attention.append(output[0])

    with ExitStack() as hooks:
        for index in layers:
            hooks.enter_context(model.model.layers[index].self_attn.register_forward_hook(capture))
        if use_hidden_cos:
            hidden, states = _forward_with_decoder_states(model.model, ids)
        else:
            hidden, states = final_hidden(model, ids), None
    return hidden, states, attention


def distillation_loss(student, teacher, ids, *, vocab_size, chunk_positions, sequences,
                      hidden_cos_weight=0.0, hidden_cos_stride=4, return_aux_metrics=False,
                      phase2_attn_cos_weight=0.0, phase2_attn_layers=(), teacher_temperature=1.0,
                      gird_gram_weight=0.0, gird_cka_weight=0.0,
                      gird_layers=(), gird_subsample=128, reverse_kl_weight=0.0):
    """Return batchmean KL plus optional pre-final-RMSNorm decoder cosine loss.

    Cosine samples decoder outputs at the given stride and always includes the last layer.
    The optional detached metrics are batchmean KL and per-token hidden cosine loss (or None).
    """
    from .wave23_gird import gird_relational_loss

    use_hidden_cos = hidden_cos_weight > 0.0
    use_gird = gird_gram_weight > 0.0 or gird_cka_weight > 0.0
    use_states = use_hidden_cos or use_gird
    use_attention = phase2_attn_cos_weight > 0.0
    with torch.no_grad():
        if use_attention:
            t, t_hs, t_attn = _forward_with_attention(teacher, ids, phase2_attn_layers,
                                                      use_hidden_cos=use_states)
        elif use_states:
            t, t_hs = _forward_with_decoder_states(teacher.model, ids)
        else:
            t = final_hidden(teacher, ids)
    with shared_vocab(student):
        if use_attention:
            s, s_hs, s_attn = _forward_with_attention(student, ids, phase2_attn_layers,
                                                      use_hidden_cos=use_states)
        elif use_states:
            s, s_hs = _forward_with_decoder_states(student.model, ids)
        else:
            s = final_hidden(student, ids)
        kl = _projected_sink_kl(student, teacher, s, t, vocab_size, sequences, chunk_positions, temperature=teacher_temperature,
                                reverse_kl_weight=reverse_kl_weight)
    if not (use_states or use_attention):
        return (kl, kl.detach(), None) if return_aux_metrics else kl

    from .quarot_q10 import RotatedFinalRMSNorm, fwht

    bridge_basis = (isinstance(student.model.norm, RotatedFinalRMSNorm)
                    != isinstance(teacher.model.norm, RotatedFinalRMSNorm))
    loss = kl
    if use_gird:
        relational, _, _ = gird_relational_loss(
            s_hs, t_hs, gird_layers, gram_weight=gird_gram_weight,
            cka_weight=gird_cka_weight, subsample=gird_subsample)
        loss = loss + relational * ((ids.size(1) - 1) * len(ids) / sequences)
    if use_attention:
        if not s_attn:
            raise ValueError("The Phase II attention anchor requires at least one decoder layer")
        attention = torch.stack([
            _pgd_direction(fwht(s_out) if bridge_basis else s_out, t_out)
            for s_out, t_out in zip(s_attn, t_attn, strict=True)
        ]).mean()
        loss = loss + attention * (phase2_attn_cos_weight * len(ids) / sequences)
    if not use_hidden_cos:
        return (loss, kl.detach(), None) if return_aux_metrics else loss
    last_decoder = len(t_hs) - 1
    indices = [*range(hidden_cos_stride - 1, last_decoder, hidden_cos_stride), last_decoder]
    layer_losses = []
    for idx in indices:
        s_h = s_hs[idx][:, 1:].flatten(0, 1).float()
        if bridge_basis:
            s_h = fwht(s_h)
        t_h = t_hs[idx][:, 1:].flatten(0, 1).float()
        layer_losses.append((1.0 - F.cosine_similarity(s_h, t_h, dim=-1, eps=1e-8)).mean())
    hidden_cos = torch.stack(layer_losses).mean()
    loss = loss + hidden_cos * (hidden_cos_weight * (ids.size(1) - 1) * len(ids) / sequences)
    return (loss, kl.detach(), hidden_cos.detach()) if return_aux_metrics else loss


def _wave_decoder_inputs(backbone, hidden):
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    position_ids = torch.arange(hidden.size(1), device=hidden.device).unsqueeze(0)
    mask_args = dict(config=backbone.config, inputs_embeds=hidden, attention_mask=None,
                     past_key_values=None, position_ids=position_ids)
    masks = {"full_attention": create_causal_mask(**mask_args)}
    if backbone.has_sliding_layers:
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_args)
    position_embeddings = backbone.rotary_emb(hidden, position_ids)
    return [
        dict(attention_mask=masks[kind], position_ids=position_ids,
             position_embeddings=position_embeddings, use_cache=False)
        for kind in backbone.config.layer_types
    ]


def _wave_attention(layer, hidden, kwargs):
    return layer.self_attn(layer.input_layernorm(hidden), **kwargs)[0]


@torch.no_grad()
def _decoder_with_attention(layer, hidden, kwargs):
    delta = _wave_attention(layer, hidden, kwargs)
    mid = hidden + delta
    return mid + layer.mlp(layer.post_attention_layernorm(mid)), delta


def _blend_wave_layer(hidden, *, student, teacher, alpha, student_kwargs, teacher_kwargs, to_teacher):
    with torch.no_grad():
        teacher_attn = to_teacher(_wave_attention(teacher, to_teacher(hidden), teacher_kwargs))
    student_attn = _wave_attention(student, hidden, student_kwargs)
    mid = hidden + (1.0 - alpha) * teacher_attn + alpha * student_attn
    with torch.no_grad():
        teacher_mlp = to_teacher(teacher.mlp(teacher.post_attention_layernorm(to_teacher(mid))))
    student_mlp = student.mlp(student.post_attention_layernorm(mid))
    return mid + (1.0 - alpha) * teacher_mlp + alpha * student_mlp, student_attn


def _wave_layer_losses(hidden, teacher_hidden, attn, teacher_attn, *, hidden_cos=False):
    hidden, teacher_hidden = hidden[:, 1:].float(), teacher_hidden[:, 1:].float()
    attn, teacher_attn = attn[:, 1:].float(), teacher_attn[:, 1:].float()
    scale = hidden.size(-1) ** -0.5
    rms = torch.linalg.vector_norm(hidden, dim=-1) * scale
    teacher_rms = torch.linalg.vector_norm(teacher_hidden, dim=-1) * scale
    norm = ((rms + 1e-6) / (teacher_rms + 1e-6)).log().square().mean()
    cos = (1.0 - F.cosine_similarity(hidden, teacher_hidden, dim=-1)).mean()
    attn_cos = (1.0 - F.cosine_similarity(attn, teacher_attn, dim=-1)).mean()
    return torch.stack((norm, cos, attn_cos)), cos if hidden_cos else None


def layer_wave_loss(student, teacher, ids, alphas, *, vocab_size, chunk_positions, sequences,
                    wave_weights=(0.05, 0.05, 0.05), hidden_cos_weight=0.0, hidden_cos_stride=4):
    """Distill a hybrid decoder against a clean full-teacher trajectory."""
    from .quarot_q10 import RotatedFinalRMSNorm, fwht

    # Hadamard is its own inverse. Bridge the streams if the FP weights were left unrotated.
    to_teacher = fwht if (
        isinstance(student.model.norm, RotatedFinalRMSNorm)
        != isinstance(teacher.model.norm, RotatedFinalRMSNorm)
    ) else nn.Identity()
    with torch.no_grad():
        t = teacher.model.embed_tokens(ids)
        teacher_inputs = _wave_decoder_inputs(teacher.model, t)
    layer_losses = []
    hidden_cos_losses = []
    student_attention = []

    def record_attention(_module, _args, output):
        student_attention.append(output[0])

    with shared_vocab(student):
        s = student.model.embed_tokens(ids)
        student_inputs = _wave_decoder_inputs(student.model, s)
        for index, (s_layer, t_layer, alpha, s_args, t_args) in enumerate(zip(
            student.model.layers, teacher.model.layers, alphas, student_inputs, teacher_inputs, strict=True,
        )):
            with torch.no_grad():
                t, t_attn = _decoder_with_attention(t_layer, t, t_args)
            if alpha == 0.0:
                with torch.no_grad():
                    s = to_teacher(t_layer(to_teacher(s), **t_args))
                continue

            checkpoint = s_layer.training and s_layer.gradient_checkpointing
            if alpha == 1.0:
                with s_layer.self_attn.register_forward_hook(record_attention):
                    s = s_layer(s, **s_args)
                s_attn = student_attention.pop()
            else:
                blend = partial(_blend_wave_layer, student=s_layer, teacher=t_layer, alpha=alpha,
                                student_kwargs=s_args, teacher_kwargs=t_args, to_teacher=to_teacher)
                s, s_attn = s_layer._gradient_checkpointing_func(blend, s) if checkpoint else blend(s)
            use_hidden_cos = hidden_cos_weight > 0 and (
                (index + 1) % hidden_cos_stride == 0 or index == len(alphas) - 1
            )
            compare = partial(_wave_layer_losses, hidden_cos=use_hidden_cos)
            inputs = (s, to_teacher(t), s_attn, to_teacher(t_attn))
            metrics, hidden_cos = (
                s_layer._gradient_checkpointing_func(compare, *inputs) if checkpoint else compare(*inputs)
            )
            layer_losses.append(metrics)
            if hidden_cos is not None:
                hidden_cos_losses.append(hidden_cos)

        with torch.no_grad():
            t = teacher.model.norm(t)[:, 1:].flatten(0, 1)
        s = student.model.norm(s)[:, 1:].flatten(0, 1)
        w = head_weight(student, s.dtype)[:vocab_size]
        if isinstance(student.lm_head, Q10TiedVocab):
            student.lm_head.observe_input(s)
        kl = _ProjectedKL.apply(s, w, t, teacher.lm_head.weight[:vocab_size], sequences, chunk_positions, 1.0)
    metrics = torch.stack(layer_losses).mean(0) if layer_losses else kl.new_zeros(3)
    microbatch_fraction = len(ids) / sequences
    position_scale = (ids.size(1) - 1) * microbatch_fraction
    loss = kl + metrics.dot(metrics.new_tensor(wave_weights)) * position_scale
    hidden_cos = torch.stack(hidden_cos_losses).mean() if hidden_cos_losses else None
    if hidden_cos is not None:
        loss = loss + hidden_cos * (hidden_cos_weight * position_scale)
        hidden_cos = hidden_cos.detach()
    return loss, kl.detach(), metrics.detach(), hidden_cos


def _pgd_attention_output(layer, hidden, kwargs):
    attention = []

    def capture(_module, _args, output):
        attention.append(output[0])

    with layer.self_attn.register_forward_hook(capture):
        hidden = layer(hidden, **kwargs)
    return hidden, attention[0]


def _pgd_direction(student_hidden, teacher_hidden, pgd_loss_type="cosine"):
    s, t = student_hidden[:, 1:].float(), teacher_hidden[:, 1:].float()
    if pgd_loss_type == "cosine":
        return (1.0 - F.cosine_similarity(s, t, dim=-1)).mean()
    if pgd_loss_type == "mse":
        return F.mse_loss(s, t)
    if pgd_loss_type in ("norm_mse", "pre_norm_mse"):
        return ((s - t).square().sum(-1) / t.square().sum(-1).clamp_min(1e-6)).mean()
    raise ValueError(f"Unknown PGD loss type {pgd_loss_type}")


def pgd_prefix_loss(student, teacher, ids, frontier, *, sequences, attn_cos_weight=0.05, pgd_loss_type="cosine"):
    """Run only the active prefixes and return the scaled loss and detached alignment metrics."""
    loss, metrics, _, _ = _pgd_prefix_loss(
        student, teacher, ids, frontier, sequences=sequences,
        attn_cos_weight=attn_cos_weight, pgd_loss_type=pgd_loss_type,
    )
    return loss, metrics


def _pgd_prefix_loss(student, teacher, ids, frontier, *, sequences, attn_cos_weight, pgd_loss_type):
    from .quarot_q10 import RotatedFinalRMSNorm, fwht

    if not 0 <= frontier < len(student.model.layers):
        raise ValueError("PGD frontier must be a decoder layer")
    if (isinstance(student.model.norm, RotatedFinalRMSNorm)
            != isinstance(teacher.model.norm, RotatedFinalRMSNorm)):
        to_teacher = fwht
    else:
        to_teacher = nn.Identity()
    with torch.no_grad():
        t = teacher.model.embed_tokens(ids)
        t_inputs = _wave_decoder_inputs(teacher.model, t)
    embed = student.model.embed_tokens
    # Tied vocab shares parameters between embedding and projection.
    s = embed.embed(ids) if isinstance(embed, Q10TiedVocab) else embed(ids)
    s_inputs = _wave_decoder_inputs(student.model, s)
    pre_norm_mse = pgd_loss_type == "pre_norm_mse"
    attention_loss_type = "cosine" if pre_norm_mse else pgd_loss_type
    attn_losses = []
    for index in range(frontier + 1):
        s_layer, t_layer = student.model.layers[index], teacher.model.layers[index]
        if attn_cos_weight > 0:
            with torch.no_grad():
                t, t_attn = _pgd_attention_output(t_layer, t, t_inputs[index])
            s, s_attn = _pgd_attention_output(s_layer, s, s_inputs[index])
            attn_losses.append(_pgd_direction(to_teacher(s_attn), t_attn, attention_loss_type))
        else:
            with torch.no_grad():
                t = t_layer(t, **t_inputs[index])
            s = s_layer(s, **s_inputs[index])

    teacher_prefix = t
    s = to_teacher(s)
    if not pre_norm_mse and frontier + 1 < len(teacher.model.layers):
        next_norm = teacher.model.layers[frontier + 1].input_layernorm
        with torch.no_grad():
            t = next_norm(t)
        # Keep gradients to the student prefix while freezing the teacher norm.
        norm_params = {name: param.detach() for name, param in next_norm.named_parameters()}
        s = torch.func.functional_call(next_norm, norm_params, (s,))
    direction = _pgd_direction(s, t, pgd_loss_type)
    attention = torch.stack(attn_losses).mean() if attn_losses else direction.new_zeros(())
    loss = (direction + attn_cos_weight * attention) * (len(ids) / sequences)
    return loss, torch.stack((direction.detach(), attention.detach())), teacher_prefix, t_inputs


@torch.no_grad()
def _pgd_suffix_input(student, teacher, hidden, noise_rel):
    from .quarot_q10 import RotatedFinalRMSNorm, fwht

    if (isinstance(student.model.norm, RotatedFinalRMSNorm)
            != isinstance(teacher.model.norm, RotatedFinalRMSNorm)):
        hidden = fwht(hidden)
    if noise_rel == 0:
        return hidden
    fp32 = hidden.float()
    rms = fp32.square().mean(dim=-1, keepdim=True).sqrt()
    noise = torch.randn_like(fp32).mul_(rms * noise_rel)
    return noise.add_(fp32).to(hidden.dtype)


def _pgd_bidir_loss(student, teacher, ids, frontier, suffix_start, *, sequences,
                    attn_cos_weight, noise_rel, suffix_kl_weight, vocab_size, chunk_positions):
    with shared_vocab(student):
        prefix_loss, metrics, t, t_inputs = _pgd_prefix_loss(
            student, teacher, ids, frontier, sequences=sequences,
            attn_cos_weight=attn_cos_weight, pgd_loss_type="cosine",
        )
        with torch.no_grad():
            for index in range(frontier + 1, suffix_start):
                t = teacher.model.layers[index](t, **t_inputs[index])
            s = _pgd_suffix_input(student, teacher, t, noise_rel)
            for index in range(suffix_start, len(teacher.model.layers)):
                t = teacher.model.layers[index](t, **t_inputs[index])
            t = teacher.model.norm(t)
        s_inputs = _wave_decoder_inputs(student.model, s)
        for index in range(suffix_start, len(student.model.layers)):
            s = student.model.layers[index](s, **s_inputs[index])
        s = student.model.norm(s)
        kl = _projected_sink_kl(student, teacher, s, t, vocab_size, sequences, chunk_positions)
    # Match the per-position normalization of the prefix cosine losses.
    kl = kl / (ids.size(1) - 1)
    return prefix_loss + suffix_kl_weight * kl, metrics, kl.detach()


def auxiliary_loss(modules):
    """Return the per-weight mean penalty for the most recent student forward."""
    total = 0
    penalties = []
    for module in modules:
        if module._aux is not None:
            count = module.out_features * module.in_features
            penalties.append(module._aux * count)
            total += count
            module._aux = None
    return torch.stack(penalties).sum() / total if penalties else None


def train_step(student, teacher, batches, optimizer, *, vocab_size, chunk_positions=128,
               lambda_sq=0.0, lambda_bin=0.0, norm_wd=0.0, bop_update=None, renorm_rho=None,
               hidden_cos_weight=0.0, hidden_cos_stride=4, return_aux_metrics=False,
               spectral_probes=None, hard_margin_cap=None, hard_margin_cap_mode="relative", wave_alphas=None,
               wave_weights=(0.05, 0.05, 0.05), pgd_frontier_layer=None, pgd_attn_cos_weight=0.05,
               pgd_staggered_kl=False, pgd_loss_type="cosine", phase2_attn_cos_weight=0.0,
               phase2_attn_layers=(), pgd_bidir_suffix_start=None, pgd_bidir_noise_rel=0.35,
               pgd_bidir_suffix_kl_weight=1.0, teacher_temperature=1.0,
               gird_gram_weight=0.0, gird_cka_weight=0.0,
               gird_layers=(), gird_subsample=128, reverse_kl_weight=0.0):
    """Train one accumulated step and return sink KL, flips, and optional loss metrics.

    PGD prefix steps return the two prefix alignment metrics, with KL from the
    suffix when it is active and None otherwise.
    """
    layers = student.model.layers
    if pgd_bidir_suffix_start is not None:
        if pgd_frontier_layer is None or not pgd_frontier_layer < pgd_bidir_suffix_start <= len(layers):
            raise ValueError("Bidirectional PGD requires a suffix disjoint from the active prefix")
        if pgd_bidir_suffix_start == len(layers):
            pgd_bidir_suffix_start = None
    if pgd_frontier_layer is not None:
        modules = quantized_modules(layers[:pgd_frontier_layer + 1])
        vocab = [student.model.embed_tokens]
        if pgd_bidir_suffix_start is not None:
            modules.extend(quantized_modules(layers[pgd_bidir_suffix_start:]))
            vocab.append(student.lm_head)
        modules.extend(quantized_modules(nn.ModuleList(vocab)))
        modules = [module for module in modules if module.phi.requires_grad]
    else:
        modules = quantized_modules(student)
        if pgd_staggered_kl:
            # Frozen weights still carry input gradients through the full decoder.
            modules = [module for module in modules if module.phi.requires_grad]
    for module in modules:
        module.capture_bop_grad = bop_update is not None
    optimizer.zero_grad(set_to_none=True)
    n_sequences = sum(len(ids) for ids in batches)
    total = batches[0].new_zeros((), dtype=torch.float32)
    use_hidden_cos = hidden_cos_weight > 0.0
    use_gird = gird_gram_weight > 0.0 or gird_cka_weight > 0.0
    if use_gird and (pgd_frontier_layer is not None or wave_alphas is not None):
        raise ValueError("This GIRD arm requires end-to-end hard STE")
    total_hidden_cos = torch.zeros_like(total) if use_hidden_cos and return_aux_metrics else None
    if pgd_frontier_layer is not None:
        total_pgd = total.new_zeros(2)
    if wave_alphas is not None:
        total_wave = total.new_zeros(3)
        layers = student.model.layers
        inactive_modules = {module for layer, alpha in zip(layers, wave_alphas, strict=True)
                            if alpha == 0.0 for module in quantized_modules(layer)}
        modules = [module for module in modules if module not in inactive_modules]
    if hard_margin_cap is not None:
        for module in modules:
            module.set_hard_margin_cap(hard_margin_cap, hard_margin_cap_mode)
    split = (len(batches) // 2 if isinstance(optimizer, _FactoredAdamW)
             and optimizer.lat_opt == "spectral_repro"
             and optimizer.spectral_settings["spectral_noise_scale"] > 0 else 0)
    first_half = split_fraction = None
    for microbatch, ids in enumerate(batches, start=1):
        if pgd_frontier_layer is not None:
            if pgd_bidir_suffix_start is None:
                loss, pgd_metrics = pgd_prefix_loss(student, teacher, ids, pgd_frontier_layer,
                                                    sequences=n_sequences, attn_cos_weight=pgd_attn_cos_weight,
                                                    pgd_loss_type=pgd_loss_type)
            else:
                loss, pgd_metrics, suffix_kl = _pgd_bidir_loss(
                    student, teacher, ids, pgd_frontier_layer, pgd_bidir_suffix_start,
                    sequences=n_sequences, attn_cos_weight=pgd_attn_cos_weight,
                    noise_rel=pgd_bidir_noise_rel, suffix_kl_weight=pgd_bidir_suffix_kl_weight,
                    vocab_size=vocab_size, chunk_positions=chunk_positions,
                )
                total += suffix_kl
            total_pgd.add_(pgd_metrics, alpha=len(ids) / n_sequences)
        elif wave_alphas is not None:
            loss, kl, wave_metrics, hidden_cos = layer_wave_loss(
                student, teacher, ids, wave_alphas, vocab_size=vocab_size, chunk_positions=chunk_positions,
                sequences=n_sequences, wave_weights=wave_weights, hidden_cos_weight=hidden_cos_weight,
                hidden_cos_stride=hidden_cos_stride,
            )
            total_wave.add_(wave_metrics, alpha=len(ids) / n_sequences)
            if total_hidden_cos is not None and hidden_cos is not None:
                total_hidden_cos.add_(hidden_cos, alpha=len(ids) / n_sequences)
        elif use_hidden_cos or phase2_attn_cos_weight > 0.0 or use_gird:
            loss, kl, hidden_cos = distillation_loss(
                student, teacher, ids, vocab_size=vocab_size, chunk_positions=chunk_positions,
                sequences=n_sequences, hidden_cos_weight=hidden_cos_weight,
                hidden_cos_stride=hidden_cos_stride, return_aux_metrics=True,
                phase2_attn_cos_weight=phase2_attn_cos_weight, phase2_attn_layers=phase2_attn_layers,
                teacher_temperature=teacher_temperature,
                gird_gram_weight=gird_gram_weight, gird_cka_weight=gird_cka_weight,
                gird_layers=gird_layers, gird_subsample=gird_subsample,
                reverse_kl_weight=reverse_kl_weight)
            if total_hidden_cos is not None:
                total_hidden_cos.add_(hidden_cos, alpha=len(ids) / n_sequences)
        else:
            kl = distillation_loss(student, teacher, ids, vocab_size=vocab_size,
                                   chunk_positions=chunk_positions, sequences=n_sequences,
                                   teacher_temperature=teacher_temperature,
                                   reverse_kl_weight=reverse_kl_weight)
            loss = kl
        penalty = auxiliary_loss(modules)
        if penalty is not None:
            squeeze = (modules[0].phase == "squeeze" if wave_alphas is None
                       else any(module.phase == "squeeze" for module in modules))
            coefficient = lambda_sq if squeeze else lambda_bin
            loss = loss + penalty * (coefficient * len(ids) / n_sequences)
        loss.backward()
        if pgd_frontier_layer is None:
            total += kl.detach()
        if microbatch == split:
            first_half = {p: p.grad.to(torch.bfloat16, copy=True) for p in optimizer.spectral_params
                          if p.grad is not None}
            split_fraction = sum(len(ids) for ids in batches[:split]) / n_sequences
    flips = batches[0].new_zeros(2)
    with torch.no_grad():
        if norm_wd:
            for path in norm_paths(student):
                gain = student.get_submodule(path).log_gain
                if gain.grad is not None:
                    gain.grad.add_(gain, alpha=norm_wd)
        for module in modules:
            module._aux = None  # A checkpointed decoder layer may have replayed the forward.
            if bop_update is not None and module.mode == "bop2":
                flips += module.bop2_step(**bop_update)
    if isinstance(optimizer, _FactoredAdamW) and optimizer.spectral_params:
        optimizer.step(split_gradients=first_half, split_fraction=split_fraction, spectral_probes=spectral_probes)
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for module in modules:
        module.project_latent()
        if renorm_rho is not None and getattr(module, "w_lat", None) is not None:
            if module.w_lat.requires_grad and not isinstance(module, Q10TiedVocab):
                renorm_group_rms_(module.w_lat, renorm_rho)
    if pgd_frontier_layer is not None:
        return (total if pgd_bidir_suffix_start is not None else None), flips, total_pgd
    mean_kl = total / (batches[0].size(1) - 1)
    if wave_alphas is not None:
        return mean_kl, flips, total_hidden_cos, total_wave
    return (mean_kl, flips, total_hidden_cos) if return_aux_metrics else (mean_kl, flips)


@torch.enable_grad()
def diagnose_teacher_bwd_gradients(student, teacher, diag_batches, *, vocab_size, chunk_positions, lam):
    """Measure sink-KL latent gradients on q_proj and down_proj for each probe layer."""
    modules = [student.get_submodule(path) for path in body_paths(student)]
    last = student.config.num_hidden_layers - 1
    probes = {}
    for layer in sorted({0, min(14, last), min(27, last)}):
        block = student.model.layers[layer]
        projections = {"q_proj": block.self_attn.q_proj, "down_proj": block.mlp.down_proj}
        latents = {name: module.w_lat for name, module in projections.items()
                   if hasattr(module, "w_lat") and module.w_lat.requires_grad}
        if latents:
            probes[f"L{layer}"] = latents
    student.zero_grad(set_to_none=True)
    if not probes:
        return {}

    params = [latent for latents in probes.values() for latent in latents.values()]
    state = [(m.teacher_bwd_lambda, m._aux) for m in modules]
    vocab_aux = student.lm_head._aux if isinstance(student.lm_head, Q10TiedVocab) else None
    training = [(module, module.training) for module in student.modules()]
    device = params[0].device
    rng_devices = [device] if device.type == "cuda" else []
    sums = {}
    reports = {(layer, projection): dict(cos_ord_vs_mix=[], repro_ord=[], repro_mix=[], norm_ratio_mix_over_ord=[])
               for layer, latents in probes.items() for projection in (None, *latents)}

    def measure(ids, mix):
        for module in modules:
            module.teacher_bwd_lambda = mix
        loss = distillation_loss(student, teacher, ids, vocab_size=vocab_size,
                                 chunk_positions=chunk_positions, sequences=len(ids))
        gradients = iter(torch.autograd.grad(loss, params))
        result = {}
        for layer, latents in probes.items():
            projections = {(layer, name): next(gradients).detach().to(device="cpu", dtype=torch.float32).flatten()
                           for name in latents}
            result[layer, None] = torch.cat(tuple(projections.values()))
            result.update(projections)
        return result

    student.train()
    try:
        with torch.random.fork_rng(devices=rng_devices):
            for batch_index, ids in enumerate(diag_batches):
                ids = ids.to(device)
                # Use the same stochastic weight samples for both gradients.
                with torch.random.fork_rng(devices=rng_devices):
                    ordinary = measure(ids, 0.0)
                mixed = measure(ids, lam)
                for name, metrics in reports.items():
                    ord_grad, mix_grad = ordinary[name], mixed[name]
                    ord_norm, mix_norm = ord_grad.norm().item(), mix_grad.norm().item()
                    if ord_norm:
                        metrics["norm_ratio_mix_over_ord"].append(mix_norm / ord_norm)
                    ord_grad.div_(ord_norm if ord_norm else 1.0)
                    mix_grad.div_(mix_norm if mix_norm else 1.0)
                    cosine = ord_grad.dot(mix_grad).item()
                    metrics["cos_ord_vs_mix"].append(max(-1.0, min(cosine, 1.0)))
                    if batch_index == 0:
                        sums[name] = (ord_grad, mix_grad)
                    else:
                        # The dot with the sum of normalized gradients covers every prior batch.
                        for metric, grad, prev in zip(("repro_ord", "repro_mix"), (ord_grad, mix_grad), sums[name]):
                            metrics[metric].append(grad.dot(prev).item())
                            prev.add_(grad)
    finally:
        for module, (old_lam, aux) in zip(modules, state, strict=True):
            module.teacher_bwd_lambda, module._aux = old_lam, aux
        if isinstance(student.lm_head, Q10TiedVocab):
            student.lm_head._aux = vocab_aux
        for module, was_training in training:
            module.training = was_training
        student.zero_grad(set_to_none=True)

    for metrics in reports.values():
        for name in ("repro_ord", "repro_mix"):
            values = metrics[name]
            pairs = math.comb(len(values) + 1, 2)
            cosine = math.fsum(values) / pairs if pairs else None
            metrics[name] = max(-1.0, min(cosine, 1.0)) if cosine is not None else None
        for name in ("cos_ord_vs_mix", "norm_ratio_mix_over_ord"):
            metrics[name] = fmean(metrics[name]) if metrics[name] else None
    return {layer: {**reports[layer, None],
                    "projections": {name: reports[layer, name] for name in latents}}
            for layer, latents in probes.items()}


@contextmanager
def _evaluation_weights(model, hard):
    was_training = model.training
    model.eval()
    modules = quantized_modules(model)
    previous_hard = [module.hard_eval for module in modules]
    embed = model.model.embed_tokens
    dtype = embed.compute_dtype if isinstance(embed, Q10TiedVocab) else embed.weight.dtype
    try:
        for module in modules:
            module.hard_eval = hard
            module._cached_weight = module.effective_weight(dtype=dtype)
        yield
    finally:
        for module, hard_eval in zip(modules, previous_hard, strict=True):
            module._cached_weight = None
            module.hard_eval = hard_eval
        model.train(was_training)


@torch.no_grad()
def cache_eval_teacher(teacher, windows, device, batch_size):
    return {domain: torch.cat([final_hidden(teacher, ids.to(device)).cpu() for ids in rows.split(batch_size)])
            for domain, rows in windows.items()}


@torch.no_grad()
def evaluate(student, teacher, windows, teacher_cache, *, device, vocab_size, batch_size,
             chunk_positions=128, hard=False, return_sequence_kl=False, teacher_head_weight=None,
             return_sequence_nll=False):
    """Report sink KL and shifted PPL, with optional per-sequence KL and NLL in window order.

    Supply teacher_head_weight when the cached hidden states use a saved teacher head.
    """
    results = {}
    sequence_kl = []
    sequence_nll = []
    teacher_head = (teacher.lm_head.weight if teacher_head_weight is None else teacher_head_weight)[:vocab_size]
    with _evaluation_weights(student, hard):
        for domain, rows in windows.items():
            kl_sum, nll_sum = torch.zeros(2, device=device, dtype=torch.float64)
            domain_sequence_kl = []
            length = rows.size(1)
            ppl = domain in ("c4_val", "wikitext2_val")
            for ids, t in zip(rows.split(batch_size), teacher_cache[domain].split(batch_size), strict=True):
                ids = ids.to(device)
                s = final_hidden(student, ids).flatten(0, 1)
                t = t.to(device).flatten(0, 1)
                student_head = head_weight(student, s.dtype)[:vocab_size]
                labels = ids.roll(-1, dims=1).flatten() if ppl or return_sequence_nll else None
                if return_sequence_kl:
                    position_kl = torch.empty(len(s), device=device, dtype=torch.float32)
                if return_sequence_nll:
                    position_nll = torch.empty(len(s), device=device, dtype=torch.float32)
                for start in range(0, len(s), chunk_positions):
                    end = min(start + chunk_positions, len(s))
                    positions = torch.arange(start, end, device=device).remainder(length)
                    log_q = F.linear(s[start:end], student_head).float().log_softmax(-1)
                    p = F.linear(t[start:end], teacher_head).float().softmax(-1)
                    kl = F.kl_div(log_q, p, reduction="none").sum(-1)
                    kl_sum += (kl * (positions != 0)).sum(dtype=torch.float64)
                    if return_sequence_kl:
                        position_kl[start:end] = kl
                    if labels is not None:
                        nll = -log_q.gather(-1, labels[start:end, None]).squeeze(-1)
                        if ppl:
                            nll_sum += (nll * (positions < length - 1)).sum(dtype=torch.float64)
                        if return_sequence_nll:
                            position_nll[start:end] = nll
                if return_sequence_kl:
                    domain_sequence_kl.append(position_kl.view(-1, length)[:, 1:].mean(-1, dtype=torch.float64))
                if return_sequence_nll:
                    sequence_nll.extend(position_nll.view(-1, length)[:, :-1].mean(-1, dtype=torch.float64).tolist())
            if return_sequence_kl:
                sequence_kl.extend(torch.cat(domain_sequence_kl).tolist())
            count = len(rows) * (length - 1)
            row = dict(sink_kl=float(kl_sum) / count, token_count=count, raw_token_count=rows.numel())
            if ppl:
                row.update(ppl=math.exp(float(nll_sum) / count), ppl_token_count=count)
            results[domain] = row
    tokens = sum(row["token_count"] for row in results.values())
    report = dict(sink_kl=sum(row["sink_kl"] * row["token_count"] for row in results.values()) / tokens,
                  token_count=tokens, by_domain=results,
                  c4_ppl=results["c4_val"]["ppl"], wt2_ppl=results["wikitext2_val"]["ppl"])
    if return_sequence_kl:
        report["sequence_kl"] = sequence_kl
    if return_sequence_nll:
        report["sequence_nll"] = sequence_nll
    return report


def magnitude_deciles(weight, *, device="cpu"):
    """Label per-matrix absolute-magnitude ranks using stable row-major ties."""
    weight = weight.detach().to(device).flatten()
    order = weight.abs().argsort(stable=True)
    deciles = torch.empty(len(weight), dtype=torch.uint8, device=weight.device)
    for index in range(10):
        start, end = index * len(weight) // 10, (index + 1) * len(weight) // 10
        deciles[order[start:end]] = index
    return deciles


@torch.no_grad()
def magnitude_probes(teacher):
    last = teacher.config.num_hidden_layers - 1
    layers = {0, min(14, last), min(27, last)}
    probes = {}
    for path in body_paths(teacher):
        if int(path.split(".")[2]) not in layers:
            continue
        probes[path] = magnitude_deciles(teacher.get_submodule(path).weight)
    return probes


def _decile_counts(changed, deciles):
    bins = deciles.to(changed.device, dtype=torch.long).add_(changed.reshape(-1).long(), alpha=10)
    return bins.bincount(minlength=20).cpu().reshape(2, 10)


def _decile_report(counts):
    return {f"d{i}": int(flipped) / int(total) if total else None
            for i, (flipped, total) in enumerate(zip(counts[1], counts.sum(0), strict=True))}


def _mean_frobenius(matrix_stats):
    if not matrix_stats:
        return None, None
    rho, alpha = zip(*matrix_stats)
    return fmean(rho), fmean(alpha)


@torch.no_grad()
def mobility_stats(student, teacher, probes):
    paths = list(body_paths(student))
    if isinstance(student.lm_head, Q10TiedVocab):
        paths.append("lm_head")
    per_layer = {int(path.split(".")[2]): torch.zeros(2, 10, dtype=torch.long) for path in probes}
    matrix_stats = {i: [] for i in per_layer}
    device = next(student.parameters()).device
    num_layers = student.config.num_hidden_layers
    flip_counts = torch.zeros(num_layers + 1, device=device, dtype=torch.long)
    layer_totals = [0] * num_layers
    gap = flip_counts.new_zeros((), dtype=torch.float64)
    total = 0
    for path in paths:
        module = student.get_submodule(path)
        width = module.in_features
        count = module.out_features * width
        layer = -1 if path == "lm_head" else int(path.split(".")[2])
        flip_counter = flip_counts[layer]
        if layer >= 0:
            layer_totals[layer] += count
        ref = teacher.get_submodule(path).weight
        labels = probes.get(path)
        if labels is not None:
            hard_scales = module.scales().half().float()
            totals = gap.new_zeros(3)
            cross, pred_sq, ref_sq = totals.unbind()
        progressive = module.phase == "progressive"
        for rows, groups in module._source_chunks():
            block = groups.flatten(1)
            reference = ref[rows, :width]
            changed = (block >= 0) != (reference >= 0)
            flip_counter += changed.sum()
            if progressive:
                analytical = groups.abs().mean(-1).clamp_min_(1e-6) if module.mode == "prog_dualscale" else None
            if labels is not None:
                start, end = rows.start * width, rows.stop * width
                per_layer[layer] += _decile_counts(changed, labels[start:end])
                scales = hard_scales[rows]
                w_hard = scales[:, :, None] * sign_nz(groups, dtype=torch.int8)
                ref_block = reference.float().reshape_as(groups)
                cross.add_((w_hard * ref_block).sum(dtype=torch.float64))
                pred_sq.add_(w_hard.square_().sum(dtype=torch.float64))
                ref_sq.add_(ref_block.square().sum(dtype=torch.float64))
                del w_hard, ref_block
            if module.phase == "squeeze":
                m = block.clamp(-1, 1)
                gap += m.square_().neg_().add_(1).sum(dtype=torch.float64)
            elif module.phase == "anneal":
                m = (block / module.temperature).tanh_()
                gap += m.square_().neg_().add_(1).sum(dtype=torch.float64)
            elif progressive:
                m = ((groups / analytical[:, :, None]) * module.prog_t).tanh_()
                gap += m.square_().neg_().add_(1).sum(dtype=torch.float64)
        if labels is not None:
            dot, pred_norm_sq, ref_norm_sq = totals.tolist()
            if ref_norm_sq:
                matrix_stats[layer].append((math.sqrt(pred_norm_sq / ref_norm_sq), dot / ref_norm_sq))
        total += count
    probe_layers = {}
    for layer, counts in per_layer.items():
        rho, alpha = _mean_frobenius(matrix_stats[layer])
        probe_layers[f"L{layer}"] = dict(**_decile_report(counts), rho_F=rho, alpha_F=alpha)
    rho, alpha = _mean_frobenius([stats for matrices in matrix_stats.values() for stats in matrices])
    *body_flips, head_flips = flip_counts.tolist()
    thirds = [[], [], []]
    for layer, (flips, count) in enumerate(zip(body_flips, layer_totals, strict=True)):
        thirds[3 * layer // num_layers].append(flips / count)
    return dict(flip_frac_total=(sum(body_flips) + head_flips) / total,
                body_flip_frac=sum(body_flips) / sum(layer_totals),
                layer_flip_thirds=[fmean(third) if third else None for third in thirds],
                mean_1_minus_m2=float(gap) / total,
                **_decile_report(sum(per_layer.values(), torch.zeros(2, 10, dtype=torch.long))),
                probe_mean_rho_F=rho, probe_mean_alpha_F=alpha, probe_layers=probe_layers)


@torch.no_grad()
def checkpoint_sign_hamming(student, prev_signs=None):
    """Return consecutive-rung Hamming metrics and packed CPU signs for the next rung."""
    signs = {}
    flips, total = 0, 0
    popcount = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for name, module in student.named_modules():
        if not isinstance(module, Q10Linear):
            continue
        packed = torch.empty((module.out_features, module.in_features // 8), dtype=torch.uint8)
        for rows, block in module._source_chunks():
            bits = (block.flatten(1) >= 0).cpu().numpy()
            packed[rows] = torch.from_numpy(np.packbits(bits, axis=1, bitorder="little"))
            if prev_signs is not None:
                previous = prev_signs[name][rows].numpy()
                flips += int(popcount[np.bitwise_xor(packed[rows].numpy(), previous)].sum())
        signs[name] = packed
        total += module.out_features * module.in_features
    return dict(ckpt_flip_count=flips if prev_signs is not None else None,
                ckpt_flip_frac=flips / total if prev_signs is not None else None), signs


@torch.no_grad()
def bonsai_forensics(path, teacher, mapping, probes):
    """Use the serialized FP16 scales and sign bits before BF16 evaluation casts."""
    _, infos, start = read_gguf_metadata_and_tensors(path)
    deciles = torch.zeros(2, 10, dtype=torch.long)
    matrices, norms = {}, {}
    total_flips, total_weights = 0, 0
    with path.open("rb") as f:
        for name, hf in mapping.items():
            info = infos[name]
            reference = teacher.get_parameter(hf).detach().cpu()
            if info.ttype == F32:
                candidate = dequantize_gguf_tensor(f, start, info)
                reference = reference.float()
                norms[name] = float((candidate - reference).norm() / reference.norm())
                continue
            reference = reference[:info.shape[0]].reshape(-1, GROUP_SIZE)
            labels = probes.get(hf.removesuffix(".weight"))
            counts = torch.zeros_like(deciles)
            cross = prediction_sq = reference_sq = 0.0
            flips, offset = 0, 0
            all_scales = []
            for scales, signs in iter_q10_blocks(f, start, info):
                scale, sign = torch.from_numpy(scales), torch.from_numpy(signs)
                all_scales.append(scale.abs())
                candidate = scale[:, None] * sign
                ref = reference[offset:offset + len(scale)].float()
                changed = (ref >= 0) != ((sign > 0) ^ (scale[:, None] < 0))
                flips += int(changed.sum())
                if labels is not None:
                    counts += _decile_counts(changed, labels[offset * GROUP_SIZE:(offset + len(scale)) * GROUP_SIZE])
                cross += float((candidate * ref).sum(dtype=torch.float64))
                prediction_sq += float(candidate.square().sum(dtype=torch.float64))
                reference_sq += float(ref.square().sum(dtype=torch.float64))
                offset += len(scale)
            row_scales = torch.cat(all_scales).reshape(info.shape[0], -1)
            row_means = row_scales.mean(1)
            valid = row_means > 0
            cv = (row_scales.std(1, correction=0)[valid] / row_means[valid]).quantile(.5) if valid.any() else None
            count = reference.numel()
            stats = dict(flip_frac=flips / count, S_cv_within_row=float(cv) if cv is not None else None,
                         alpha_F=cross / reference_sq, rho_F=math.sqrt(prediction_sq / reference_sq))
            if labels is not None:
                stats.update(_decile_report(counts))
                deciles += counts
            matrices[name] = stats
            total_flips, total_weights = total_flips + flips, total_weights + count
    return dict(flip_frac_total=total_flips / total_weights, **_decile_report(deciles),
                matrices=matrices, rmsnorm_relative_diff=norms)
