"""Conditional g128 sign/scale re-solves with hard end-to-end KL acceptance."""

from __future__ import annotations

import math
import time
from itertools import combinations

import torch

from .binary17b_lab import (
    _ProjectedKL, _evaluation_weights, body_paths, final_hidden, head_weight, sign_nz,
)

BCS_MODES = ("scale_only", "sign_fixed_scale", "bcs_joint")


def profiled_scale(signs, c, curvature, a_min, a_max, *, rounded=True):
    """Minimize the positive-curvature conditional quadratic over one scale."""
    numerator = (signs * c).sum(-1)
    denominator = (signs * (signs @ curvature)).sum(-1)
    scale = numerator / denominator
    return _bounded_scale(scale, a_min, a_max, rounded)


def _bounded_scale(scale, a_min, a_max, rounded):
    scale = scale.clamp(min=a_min, max=a_max)
    if not rounded:
        return scale
    # Round inward at bounds that are not themselves FP16 values.
    low = torch.as_tensor(a_min, device=scale.device, dtype=scale.dtype)
    high = torch.as_tensor(a_max, device=scale.device, dtype=scale.dtype)
    lo, hi = low.half(), high.half()
    lo = torch.where(lo < low, lo.nextafter(torch.full_like(lo, math.inf)), lo)
    hi = torch.where(hi > high, hi.nextafter(torch.full_like(hi, -math.inf)), hi)
    return scale.half().clamp(min=lo, max=hi).float()


def propose_groups(signs, scales, gradient, curvature, a_min, a_max, mode, *, shortlist=8):
    """Search all single bits and pairs among the best single-bit candidates.

    Rows are independent groups with a shared positive-definite curvature.
    Returns signs, FP16-rounded scales, and positive predicted KL decreases.
    """
    if mode not in BCS_MODES:
        raise ValueError(f"Unknown BCS mode {mode}")
    b = signs.float()
    a = scales.float()
    mb = b @ curvature
    c = a[:, None] * mb - gradient
    numerator = (b * c).sum(-1)
    denominator = (b * mb).sum(-1)
    baseline = 0.5 * a.square() * denominator - a * numerator

    def score(num, den):
        scale = (a[:, None].expand_as(num) if mode == "sign_fixed_scale" else
                 _bounded_scale(num / den, a_min[:, None], a_max[:, None], True))
        value = 0.5 * scale.square() * den - scale * num
        return value, scale

    best, best_a = score(numerator[:, None], denominator[:, None])
    best, best_a = best[:, 0], best_a[:, 0]
    best_b = b.clone()
    if mode != "scale_only":
        # Flipping i changes b by -2*b_i*e_i; the pair adds the cross term.
        num_delta = -2 * b * c
        den_delta = -4 * b * mb + 4 * curvature.diagonal()
        single, single_a = score(numerator[:, None] + num_delta, denominator[:, None] + den_delta)
        value, index = single.min(-1)
        rows = torch.arange(len(b), device=b.device)
        improve = value < best
        best_b[rows, index] = torch.where(improve, -b[rows, index], b[rows, index])
        best_a = torch.where(improve, single_a[rows, index], best_a)
        best = torch.minimum(best, value)
        k = min(shortlist, b.size(1))
        if k >= 2:
            candidates = single.topk(k, largest=False).indices
            pairs = torch.tensor(list(combinations(range(k), 2)), device=b.device)
            i, j = candidates[:, pairs[:, 0]], candidates[:, pairs[:, 1]]
            num = numerator[:, None] + num_delta.gather(1, i) + num_delta.gather(1, j)
            den = (denominator[:, None] + den_delta.gather(1, i) + den_delta.gather(1, j)
                   + 8 * b.gather(1, i) * b.gather(1, j) * curvature[i, j])
            pair, pair_a = score(num, den)
            value, index = pair.min(-1)
            improve = value < best
            r = rows[improve]
            best_b[r] = b[r]
            best_b[r, i[r, index[r]]] *= -1
            best_b[r, j[r, index[r]]] *= -1
            best_a = torch.where(improve, pair_a[rows, index], best_a)
            best = torch.minimum(best, value)
    # Re-score using explicit deltas to avoid subtracting nearly equal objectives.
    delta = best_a[:, None] * best_b - a[:, None] * b
    decrease = -((gradient * delta).sum(-1) + 0.5 * (delta * (delta @ curvature)).sum(-1))
    improve = decrease > 0
    return (torch.where(improve[:, None], best_b, b), torch.where(improve, best_a, a),
            decrease.clamp_min(0))


class CalibrationKL:
    """Cache teacher states and evaluate token-mean KL on fixed windows."""

    def __init__(self, teacher, batches, vocab_size, chunk_positions=128):
        self.batches = batches
        self.count = sum(len(ids) * (ids.size(1) - 1) for ids in batches)
        if self.count <= 0:
            raise ValueError("Calibration requires nonempty windows of at least two tokens")
        self.weight = teacher.lm_head.weight[:vocab_size]
        self.chunk_positions = chunk_positions
        with torch.no_grad():
            self.hidden = [final_hidden(teacher, ids)[:, 1:].flatten(0, 1) for ids in batches]

    def loss(self, student, index):
        s = final_hidden(student, self.batches[index])[:, 1:].flatten(0, 1)
        w = head_weight(student, s.dtype)[:len(self.weight)]
        return _ProjectedKL.apply(s, w, self.hidden[index], self.weight, self.count, self.chunk_positions)

    @torch.no_grad()
    def score(self, student):
        return sum(float(self.loss(student, i)) for i in range(len(self.batches)))

    def statistics(self, student, module):
        """Gradient and block input covariance with row-wise empirical Fisher factors."""
        groups = module.in_features // 128
        device = module.s0.device
        covariance = torch.zeros(groups, 128, 128, device=device)
        gradient = torch.zeros_like(module.source(), dtype=torch.float32)
        row_fisher = torch.zeros(module.out_features, device=device)
        weight = module._cached_weight
        module._cached_weight = weight.detach().requires_grad_(True)
        captured = []
        hook = module.register_forward_hook(lambda _, inputs, output: captured.append((inputs[0], output)))
        positions = 0
        try:
            with torch.enable_grad():
                for i in range(len(self.batches)):
                    loss = self.loss(student, i)
                    x, y = captured.pop()
                    dy, = torch.autograd.grad(loss, y)
                    with torch.no_grad():
                        x = x.detach().reshape(-1, module.in_features).float()
                        dy = dy.reshape(-1, module.out_features).float()
                        gradient.flatten(1).addmm_(dy.T, x)
                        xg = x.reshape(-1, groups, 128).transpose(0, 1)
                        covariance.baddbmm_(xg.transpose(1, 2), xg)
                        row_fisher += dy.square().sum(0) * self.count
                        positions += len(x)
                    del loss, y, x, dy, xg
        finally:
            hook.remove()
            module._cached_weight = weight
        # The loss is token averaged; row_fisher approximates output curvature
        # using squared per-position output sensitivities. Cross-row/group terms
        # are omitted; the full within-group activation covariance retains pairs.
        return gradient, covariance / positions, row_fisher


@torch.no_grad()
def _propose_block(module, gradient, covariance, row_fisher, mode, *, damp, shortlist, max_groups):
    scale_base = module.s0
    analytical = module._analytical_scale()
    if analytical is not None:
        scale_base = scale_base * analytical
    lower = (scale_base * math.exp(-4)).half().float().clamp_min(0)
    upper = (scale_base * math.exp(4)).half().float().clamp_max(65504)
    scales = module.scales()
    signs = sign_nz(module.source(), dtype=torch.int8)
    new_signs, new_scales = signs.clone(), scales.clone()
    predicted = torch.zeros_like(scales)
    row_fisher = row_fisher.clamp_min(row_fisher.mean() * damp + 1e-12)
    for group in range(scales.size(1)):
        m = covariance[group]
        m.diagonal().add_(damp * m.diagonal().mean() + 1e-8)
        b, a, decrease = propose_groups(
            signs[:, group], scales[:, group], gradient[:, group] / row_fisher[:, None],
            m, lower[:, group], upper[:, group], mode, shortlist=shortlist)
        new_signs[:, group] = b
        new_scales[:, group] = a
        predicted[:, group] = decrease * row_fisher
    values, indices = predicted.flatten().topk(min(max_groups, predicted.numel()))
    indices = indices[values > 0]
    rows, groups = indices // scales.size(1), indices % scales.size(1)
    return rows, groups, new_signs[rows, groups], new_scales[rows, groups]


@torch.no_grad()
def _try_block(student, module, fit, guard, current_kl, mode, *, damp, shortlist, max_groups):
    if module.phase != "hard" or (module.mode == "prog_dualscale" and
                                  module._frozen_hard_analytical_scale is None):
        raise ValueError("BCS requires hard weights with fixed analytical scales")
    gradient, covariance, row_fisher = fit.statistics(student, module)
    rows, groups, signs, scales = _propose_block(
        module, gradient, covariance, row_fisher, mode, damp=damp, shortlist=shortlist, max_groups=max_groups)
    if not len(rows):
        return current_kl, 0.0, 0, False
    source = module.source()
    old_source = source[rows, groups].clone()
    old_phi = module.phi[rows, groups].clone()
    old_scale = module.scales()[rows, groups]
    old_signs = sign_nz(old_source)
    old_weight = module._cached_weight
    accepted = False
    try:
        if mode != "scale_only":
            if old_source.is_floating_point():
                magnitude = old_source.abs()
                magnitude = torch.where((magnitude == 0) & (signs < 0),
                                        torch.full_like(magnitude, 1e-12), magnitude)
                source[rows, groups] = magnitude * signs
            else:
                source[rows, groups] = signs
        if mode != "sign_fixed_scale":
            base = module.s0[rows, groups]
            analytical = module._analytical_scale()
            if analytical is not None:
                base = base * analytical[rows, groups]
            module.phi[rows, groups] = (scales / base).log().clamp(-4, 4)
        # Re-score the representable deployment, including the phi parameterization.
        deployed = module.scales()[rows, groups]
        delta = deployed[:, None] * sign_nz(source[rows, groups]) - old_scale[:, None] * old_signs
        fisher = row_fisher.clamp_min(row_fisher.mean() * damp + 1e-12)
        predicted = 0.0
        for group in groups.unique().tolist():
            mask = groups == group
            d = delta[mask]
            g = gradient[rows[mask], group]
            predicted -= float((g * d).sum() + 0.5 *
                               ((d * (d @ covariance[group])).sum(-1) * fisher[rows[mask]]).sum())
        if predicted <= 0 or not math.isfinite(predicted):
            return current_kl, 0.0, 0, False
        module._cached_weight = module.effective_weight(dtype=old_weight.dtype)
        after = guard.score(student)
        actual = current_kl - after
        if math.isfinite(actual) and actual > 0 and actual / predicted >= 0.1:
            accepted = True
            flips = int((old_signs != sign_nz(source[rows, groups])).sum())
            return after, predicted, flips, True
        return current_kl, 0.0, 0, False
    finally:
        if not accepted:
            source[rows, groups] = old_source
            module.phi[rows, groups] = old_phi
            module._cached_weight = old_weight


def bcs_sweep(student, fit, guard, heldout, *, mode="bcs_joint", paths=None,
              damp=0.05, shortlist=8, max_groups=4096, optimizer=None):
    """Visit blocks sequentially, refreshing the full network after every commit."""
    start = time.monotonic()
    paths = list(body_paths(student)) if paths is None else paths
    accepted_blocks, flips, predicted = 0, 0, 0.0
    if not (damp > 0 and math.isfinite(damp) and shortlist > 0 and max_groups > 0):
        raise ValueError("Invalid BCS curvature or shortlist budget")
    with torch.no_grad(), _evaluation_weights(student, hard=True):
        before = current = guard.score(student)
        disjoint_before = heldout.score(student)
        for path in paths:
            module = student.get_submodule(path)
            current, gain, changed, committed = _try_block(
                student, module, fit, guard, current, mode, damp=damp, shortlist=shortlist,
                max_groups=max_groups)
            predicted += gain
            accepted_blocks += int(committed)
            flips += changed
            if committed and optimizer is not None:
                # The discrete solve supersedes the optimizer's previous local model.
                optimizer.state.pop(module.phi, None)
                if hasattr(module, "w_lat"):
                    optimizer.state.pop(module.w_lat, None)
        disjoint_after = heldout.score(student)
    actual = before - current
    return dict(mode=mode, actual_dKL=actual, predicted_dKL=predicted,
                actual_over_pred=actual / predicted if predicted else None,
                attempted_blocks=len(paths), accepted_blocks=accepted_blocks,
                accepted_sign_flips=flips, guard_kl_before=before, guard_kl_after=current,
                disjoint_calib_kl_before=disjoint_before, disjoint_calib_kl_after=disjoint_after,
                wall_seconds=time.monotonic() - start, blocks=list(paths))


def sweep_paths(model, sweep, max_blocks):
    """Deterministic rotating block order, shared by all pilot arms."""
    paths = list(body_paths(model))
    count = min(len(paths), max_blocks)
    start = sweep * count
    # Spread small pilot sweeps across depth and projection types.
    stride = max(1, len(paths) // count)
    while math.gcd(stride, len(paths)) != 1:
        stride += 1
    return [paths[(i * stride) % len(paths)] for i in range(start, start + count)]
