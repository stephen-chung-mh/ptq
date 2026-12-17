#!/usr/bin/env python3
"""Measure body-only g128 Hamming curvature and median scale expansion."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import hashlib
import math
from pathlib import Path
from statistics import fmean, median, pstdev

import torch
from torch import nn

from make_tier0_rtn_seed import load_lab_stack


DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")
GROUP_SIZE = 128
TILE_GROUPS = (1 << 22) // GROUP_SIZE
EVAL_SEQ_LEN = 512
EVAL_SEQS_PER_DOMAIN = 32
PROJECTION_FAMILY = {
    "q_proj": "qk", "k_proj": "qk", "v_proj": "vo", "o_proj": "vo",
    "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp",
}
PRODUCTS = {"v*o": ("v_proj", "o_proj"), "up*down": ("up_proj", "down_proj")}


@dataclass
class BodyMatrix:
    path: str
    weight: torch.Tensor
    scales: torch.Tensor

    @property
    def projection(self):
        return self.path.rsplit(".", 1)[-1]

    @property
    def family(self):
        return PROJECTION_FAMILY[self.projection]


def checkpoint_signs_and_scales(module, lab):
    """Extract flattened signs and the same FP16-rounded scales as the hard forward."""
    scales = module.scales()
    signs = torch.empty((*scales.shape, GROUP_SIZE), device=scales.device, dtype=torch.int8)
    for rows, source in module._source_chunks():
        signs[rows].copy_(source if hasattr(module, "signs") else lab.sign_nz(source, dtype=torch.int8))
    return signs.flatten(1), scales


def gguf_signs_and_scales(stream, data_start, info, gguf):
    if info.ttype != gguf.Q1_0 or len(info.dims) != 2 or info.dims[0] % GROUP_SIZE:
        raise ValueError(f"Expected a Q1_0 g128 body matrix for {info.name}")
    out_features, in_features = info.shape
    signs = torch.empty((out_features * (in_features // GROUP_SIZE), GROUP_SIZE), dtype=torch.int8)
    scales = torch.empty(len(signs), dtype=torch.float32)
    start = 0
    for group_scales, group_signs in gguf.iter_q10_blocks(stream, data_start, info):
        end = start + len(group_scales)
        signs[start:end].copy_(torch.from_numpy(group_signs))
        scales[start:end].copy_(torch.from_numpy(group_scales))
        start = end
    if start != len(signs):
        raise ValueError(f"Incorrect Q1_0 block count for {info.name}")
    return signs.view(out_features, in_features), scales.view(out_features, -1)


def weight_parity(signs, scales, native, lab):
    errors = []
    for rows in lab._row_slices(native.shape):
        exact = (signs[rows].unflatten(1, (-1, GROUP_SIZE)) * scales[rows, :, None]).flatten(1)
        errors.append((exact.to(native.dtype) - native[rows]).abs_().amax())
    return torch.stack(errors).amax()


@contextmanager
def materialized_body(student, lab, gguf, gguf_path=None):
    """Use exact native hard weights in ordinary linear modules during perturbations."""
    paths = tuple(lab.body_paths(student))
    if (len(paths) != 7 * student.config.num_hidden_layers or len(set(paths)) != len(paths)
            or any(not p.startswith("model.layers.") or p.rsplit(".", 1)[-1] not in PROJECTION_FAMILY
                   for p in paths)):
        raise ValueError("Expected seven Qwen3 body projections per layer")
    if gguf_path is not None:
        _, infos, data_start = gguf.read_gguf_metadata_and_tensors(gguf_path)
        names = {target: name for name, target in gguf.bonsai_17b_mapping(infos, student).items()}
        stream = gguf_path.open("rb")
    else:
        embed = student.model.embed_tokens
        dtype = embed.compute_dtype if isinstance(embed, lab.Q10TiedVocab) else embed.weight.dtype
        stream = None

    body, originals, errors = [], [], []
    try:
        for path in paths:
            module = student.get_submodule(path)
            if stream is None:
                if not isinstance(module, lab.Q10Linear):
                    raise ValueError(f"Expected a Q10Linear checkpoint projection at {path}")
                previous_hard = module.hard_eval
                try:
                    module.hard_eval = True
                    signs, scales = checkpoint_signs_and_scales(module, lab)
                    native = module.effective_weight(dtype=torch.float32)
                finally:
                    module.hard_eval = previous_hard
                errors.append(weight_parity(signs, scales, native, lab))
                with torch.device("meta"):
                    linear = nn.Linear(module.in_features, module.out_features, bias=False)
                linear.weight = nn.Parameter(native.to(dtype), requires_grad=False)
                originals.append((path, module))
                student.set_submodule(path, linear)
                weight = linear.weight
            else:
                weight = module.weight
                signs, scales = gguf_signs_and_scales(stream, data_start, infos[names[path + ".weight"]], gguf)
                scales = scales.to(weight.device)
                errors.append(weight_parity(signs.to(weight.device), scales, weight, lab))
            body.append(BodyMatrix(path, weight, scales))
            del signs

        max_abs_diff = torch.stack(errors).max().item()
        if max_abs_diff != 0.0:
            raise RuntimeError(f"Q1_0 reconstruction disagrees with native weights: {max_abs_diff:g}")
        yield body, max_abs_diff
    finally:
        if stream is not None:
            stream.close()
        for path, module in originals:
            student.set_submodule(path, module)


def body_norms(body, scale_sq):
    family_terms = {family: [] for family in ("mlp", "qk", "vo")}
    for matrix in body:
        family_terms[matrix.family].append(scale_sq[matrix.path].sum() * GROUP_SIZE)
    by_family = {family: torch.stack(terms).sum().item() for family, terms in family_terms.items()}
    return math.fsum(by_family.values()), by_family


def sorted_quantile(values, q):
    """Linearly interpolate quantiles without torch.quantile's input size limit."""
    sorted_values = torch.sort(values.flatten()).values
    last = sorted_values.numel() - 1
    ranks = torch.as_tensor(q, dtype=torch.float64, device=values.device) * last
    ranks = torch.where(sorted_values[-1].isnan(), last, ranks)
    lower = ranks.floor().long()
    upper = ranks.ceil().long()
    return torch.lerp(sorted_values[lower], sorted_values[upper], (ranks - lower).to(values.dtype))


def family_quartiles(body, family):
    matrices = [matrix for matrix in body if matrix.family == family]
    pooled = torch.cat([matrix.scales.flatten() for matrix in matrices]).double()
    q25, q75 = sorted_quantile(pooled, (0.25, 0.75)).tolist()
    lower, upper = {}, {}
    for matrix in matrices:
        scales = matrix.scales.flatten()
        lower[matrix.path] = torch.where(scales <= q25)[0]
        upper[matrix.path] = torch.where(scales >= q75)[0]
    return q25, q75, lower, upper


def matrix_seed(eps, seed, path_idx):
    key = f"{float(eps).hex()}/{seed}/{path_idx}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def mask_tiles(groups, indices, eps, seed, limit=None):
    size = len(groups) if indices is None else len(indices)
    if limit is not None:
        size = min(size, limit * TILE_GROUPS)
    rng = torch.Generator(device=groups.device).manual_seed(seed)
    for start in range(0, size, TILE_GROUPS):
        end = min(start + TILE_GROUPS, size)
        target = slice(start, end) if indices is None else indices[start:end]
        mask = torch.rand((end - start, GROUP_SIZE), device=groups.device,
                          dtype=torch.float32, generator=rng) < eps
        yield target, mask


def flip_tile(groups, target, mask):
    if isinstance(target, slice):
        block = groups[target]
        torch.where(mask, -block, block, out=block)
    else:
        block = groups.index_select(0, target)
        torch.where(mask, -block, block, out=block)
        groups.index_copy_(0, target, block)


@contextmanager
def hamming_perturbation(body, scale_sq, eps, seed, selection=None):
    """Flip Bernoulli samples, replaying the same masks to restore the exact weights."""
    device = body[0].weight.device
    counts = torch.zeros((), device=device, dtype=torch.int64)
    dw2 = torch.zeros((), device=device, dtype=torch.float64)
    eligible_groups = 0
    completed = []
    try:
        for path_idx, matrix in enumerate(body):
            if selection is not None and matrix.path not in selection:
                continue
            groups = matrix.weight.view(-1, GROUP_SIZE)
            indices = None if selection is None else selection[matrix.path]
            eligible_groups += len(groups) if indices is None else len(indices)
            rng_seed = matrix_seed(eps, seed, path_idx)
            scales = scale_sq[matrix.path].view(-1)
            applied = [groups, indices, rng_seed, 0]
            completed.append(applied)
            for target, mask in mask_tiles(groups, indices, eps, rng_seed):
                n = mask.sum(-1, dtype=torch.int32)
                counts += n.sum(dtype=torch.int64)
                dw2 += 4.0 * (n * scales[target]).sum()
                flip_tile(groups, target, mask)
                applied[3] += 1
        yield dw2.item(), counts.item(), eligible_groups * GROUP_SIZE
    finally:
        for groups, indices, rng_seed, n_tiles in completed:
            for target, mask in mask_tiles(groups, indices, eps, rng_seed, limit=n_tiles):
                flip_tile(groups, target, mask)


def kl_scores(evaluation):
    return dict(overall=evaluation["sink_kl"],
                **{domain: evaluation["by_domain"][domain]["sink_kl"] for domain in DOMAINS})


def check_kl(reference, actual, tolerance, context):
    errors = {key: abs(actual[key] - reference[key]) for key in reference}
    if any(not math.isfinite(error) or error > tolerance for error in errors.values()):
        raise RuntimeError(f"{context} KL must agree within {tolerance:g}: {errors}")
    return max(errors.values())


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(values):
    values = [value for value in values if value is not None]
    return dict(mean=fmean(values) if values else None, std=pstdev(values) if values else None,
                n_defined=len(values))


def measure_condition(evaluate, kl_base, body, scale_sq, eps, seeds, w2_total, *,
                      selection=None, w2_family=None):
    per_seed = []
    for seed in seeds:
        with hamming_perturbation(body, scale_sq, eps, seed, selection) as (dw2, n_flipped, n_eligible):
            kl = evaluate()
        deltas = {key: kl[key] - kl_base[key] for key in kl_base}
        delta_kl = deltas.pop("overall")
        rel_dw2 = ratio(dw2, w2_total)
        record = dict(seed=seed, dw2=dw2, n_flipped=n_flipped, n_eligible=n_eligible,
                      actual_flip_frac=ratio(n_flipped, n_eligible), delta_kl=delta_kl,
                      delta_kl_by_domain=deltas)
        if selection is None:
            record.update(rel_dw2=rel_dw2, kappa_ham=ratio(delta_kl, rel_dw2))
        else:
            rel_family = ratio(dw2, w2_family)
            record.update(rel_dw2_total=rel_dw2, rel_dw2_family=rel_family,
                          kappa_ham_total=ratio(delta_kl, rel_dw2),
                          kappa_ham_family=ratio(delta_kl, rel_family))
        per_seed.append(record)
    summary = {key: summarize(row[key] for row in per_seed)
               for key in per_seed[0] if key not in ("seed", "n_eligible", "delta_kl_by_domain")}
    summary["delta_kl_by_domain"] = {
        domain: summarize(row["delta_kl_by_domain"][domain] for row in per_seed) for domain in DOMAINS
    }
    return dict(eps=eps, per_seed=per_seed, summary=summary)


def scale_statistics(values):
    return dict(median=median(values), min=min(values), max=max(values))


def teacher_scale_median(weight, lab):
    scales = []
    for rows in lab._row_slices(weight.shape):
        groups = weight[rows].to(torch.float64, copy=True).unflatten(1, (-1, GROUP_SIZE))
        scales.append(groups.abs_().mean(-1).flatten())
    return sorted_quantile(torch.cat(scales), 0.5)


def scale_expansion(student_medians, reference, lab):
    paths = tuple(student_medians)
    ref_medians = torch.stack([teacher_scale_median(reference.get_submodule(path).weight, lab)
                               for path in paths]).tolist()
    by_family = {family: [] for family in ("mlp", "qk", "vo")}
    by_projection = {projection: [] for projection in PROJECTION_FAMILY}
    by_layer, by_matrix = {}, {}
    for path, ref_median in zip(paths, ref_medians, strict=True):
        if ref_median <= 0:
            raise ValueError(f"Teacher scale median must be positive at {path}, got {ref_median:g}")
        expansion = student_medians[path] / ref_median
        projection = path.rsplit(".", 1)[-1]
        by_matrix[path] = expansion
        by_family[PROJECTION_FAMILY[projection]].append(expansion)
        by_projection[projection].append(expansion)
        by_layer.setdefault(int(path.split(".")[2]), {})[projection] = expansion
    projections = {name: scale_statistics(values) for name, values in by_projection.items()}
    return dict(
        by_matrix=by_matrix, by_family={name: scale_statistics(values) for name, values in by_family.items()},
        by_projection=projections,
        products={name: dict(product_of_projection_medians=projections[a]["median"] * projections[b]["median"],
                             per_layer=scale_statistics([layer[a] * layer[b] for layer in by_layer.values()]))
                  for name, (a, b) in PRODUCTS.items()},
    )


@torch.no_grad()
def measure(lab, gguf, quarot, student, teacher, windows, args):
    device = torch.device(args.device)
    teacher_cache = lab.cache_eval_teacher(teacher, windows, device, args.eval_batch_size)
    evaluate_model = partial(lab.evaluate, student, teacher, windows, teacher_cache,
                             device=device, vocab_size=args.vocab_size, batch_size=args.eval_batch_size,
                             chunk_positions=args.kl_chunk_positions, hard=True)

    def evaluate():
        return kl_scores(evaluate_model())

    kl_base = evaluate()
    with materialized_body(student, lab, gguf, args.bonsai_gguf) as (body, weight_error):
        # GGUF uses the loader's dense weights directly. Check the replacement checkpoint linears end to end.
        active_base = kl_base if args.bonsai_gguf is not None else evaluate()
        kl_error = check_kl(kl_base, active_base, 1e-5, "Materialized baseline")
        scale_sq = {matrix.path: matrix.scales.double().square_() for matrix in body}
        w2_total, w2_family = body_norms(body, scale_sq)
        if not math.isfinite(w2_total) or w2_total <= 0:
            raise ValueError(f"Invalid Q1_0 body squared norm: {w2_total:g}")
        n_body_weights = sum(matrix.weight.numel() for matrix in body)
        uniform = [measure_condition(evaluate, kl_base, body, scale_sq, eps, args.seeds, w2_total)
                   for eps in args.eps]
        stratified, quartiles, q4_over_q1_kappa_ratio = {}, {}, {}
        for family in ("mlp", "qk"):
            q25, q75, lower, upper = family_quartiles(body, family)
            quartiles[family] = dict(q25=q25, q75=q75, n_q1_groups=sum(map(len, lower.values())),
                                     n_q4_groups=sum(map(len, upper.values())))
            for quartile, selection in (("Q1", lower), ("Q4", upper)):
                stratified[f"{family}_{quartile}"] = measure_condition(
                    evaluate, kl_base, body, scale_sq, args.strat_eps, args.seeds, w2_total,
                    selection=selection, w2_family=w2_family[family],
                )
            pairs = zip(stratified[f"{family}_Q1"]["per_seed"], stratified[f"{family}_Q4"]["per_seed"], strict=True)
            paired_ratios = [ratio(hi["kappa_ham_total"], lo["kappa_ham_total"])
                             for lo, hi in pairs if hi["kappa_ham_total"] is not None]
            q4_over_q1_kappa_ratio[family] = summarize(paired_ratios)["mean"]
        active_restored = evaluate()
        active_drift = check_kl(active_base, active_restored, 1e-6, "Restored perturbation weights")
        medians = torch.stack([sorted_quantile(matrix.scales.double(), 0.5)
                               for matrix in body]).tolist()
        student_medians = {matrix.path: value for matrix, value in zip(body, medians, strict=True)}
    del body
    kl_restored = active_restored if args.bonsai_gguf is not None else evaluate()
    native_drift = check_kl(kl_base, kl_restored, 1e-6, "Restored native baseline")
    expansion = {"unrotated_teacher": scale_expansion(student_medians, teacher, lab)}
    rotated = quarot.rotate_qwen3_residual(teacher, wrap_final_norm=False, inplace=True)
    expansion["quarot_r1_teacher"] = scale_expansion(student_medians, rotated, lab)
    return dict(
        kl_base=kl_base, kl_restored=kl_restored, max_abs_diff=weight_error, max_abs_kl_diff=kl_error,
        restored_max_abs_kl_diff=native_drift, restored_materialized_max_abs_kl_diff=active_drift,
        n_body_matrices=len(student_medians), n_body_weights=n_body_weights,
        w2_total=w2_total, w2_family=w2_family, uniform=uniform, quartiles=quartiles, stratified=stratified,
        q4_over_q1_kappa_ratio=q4_over_q1_kappa_ratio, scale_expansion=expansion,
    )


def comma_list(value, convert):
    try:
        return tuple(convert(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid comma-separated list: {value!r}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--eval-splits", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bonsai-gguf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eps", type=partial(comma_list, convert=float), default="0.001,0.005,0.010")
    parser.add_argument("--strat-eps", type=float, default=0.005)
    parser.add_argument("--seeds", type=partial(comma_list, convert=int), default="0,1,2")
    parser.add_argument("--vocab-size", type=int, default=151_669)
    parser.add_argument("--eval-seq-len", type=int, default=EVAL_SEQ_LEN)
    parser.add_argument("--eval-seqs-per-domain", type=int, default=EVAL_SEQS_PER_DOMAIN)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--kl-chunk-positions", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    if any(not 0 <= eps <= 1 for eps in (*args.eps, args.strat_eps)):
        parser.error("Flip probabilities must be in [0, 1]")
    if min(args.vocab_size, args.eval_batch_size, args.kl_chunk_positions) < 1:
        parser.error("Vocabulary size, batch size and KL chunk size must be positive")
    if min(args.eval_seq_len, args.eval_seqs_per_domain) < 1:
        parser.error("--eval-seq-len and --eval-seqs-per-domain must be positive")

    lab, gguf, quarot, baseline = load_lab_stack()
    windows = baseline.read_eval_windows(
        args.eval_splits, seq_len=args.eval_seq_len, per_domain=args.eval_seqs_per_domain,
        vocab_size=args.vocab_size, domains=DOMAINS,
    )
    teacher = baseline.Qwen3ForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True,
    ).eval()
    if args.vocab_size > teacher.config.vocab_size:
        parser.error("--vocab-size exceeds the teacher vocabulary")
    if args.checkpoint is not None:
        student, ancestry = baseline.restore_checkpoint_student(
            args.checkpoint, args.teacher, max_vocab_size=args.vocab_size, hard_eval=True,
        )
    else:
        student = gguf.load_bonsai_17b_into_qwen3(args.bonsai_gguf, args.teacher, use_yarn=False)
        ancestry = None
        if args.vocab_size > student.config.vocab_size:
            parser.error("--vocab-size exceeds the GGUF vocabulary")

    report = measure(lab, gguf, quarot, student.to(args.device).eval(), teacher.to(args.device), windows, args)
    report.update(label=args.label, ancestry=ancestry, settings=dict(
        teacher=str(args.teacher), eval_splits=str(args.eval_splits), source=str(args.checkpoint or args.bonsai_gguf),
        source_type="checkpoint" if args.checkpoint is not None else "bonsai_gguf",
        device=args.device, forward_dtype=str(teacher.lm_head.weight.dtype), group_size=GROUP_SIZE,
        vocab_size=args.vocab_size, eval_batch_size=args.eval_batch_size, kl_chunk_positions=args.kl_chunk_positions,
        eval_seq_len=args.eval_seq_len, eval_seqs_per_domain=args.eval_seqs_per_domain, seeds=args.seeds,
    ))
    baseline.write_report(args.output, report)
    print(f"{args.output}  KL={report['kl_base']['overall']:.6f}  "
          f"restored KL drift={report['restored_max_abs_kl_diff']:.3g}", flush=True)


if __name__ == "__main__":
    main()
