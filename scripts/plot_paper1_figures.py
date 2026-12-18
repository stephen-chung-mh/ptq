"""Render the three paper figures from the accompanying JSON reports."""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
from PIL import Image

try:
    from scipy.stats import t as student_t
except ImportError:
    student_t = None


BLUE = "#163d64"
TEAL = "#107e78"
ORANGE = "#ac572c"
PURPLE = "#77568f"
GRAY = "#656a70"
DARK = "#20262c"
RED = "#9b2c2c"
COOLDOWN = "#e6f2f0"
ASCENT = "#faf0ef"
SLOT2_REPORTS = ("pb-slot2-unrot-16m.json", "pb-slot2-rot-16m.json")
GHOST_REPORT = "diag-h32-ns5-ghost-w10cool120.json"
LEGACY_GHOST_REPORT = "diag-h32-ns5-ghost-w10r2.json"
DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")

# Paper 1 Table 2, through the W9 cooled checkpoint.
COOLED_MILESTONES = (
    (402.7, 0.8421, 0.7642, 1.0410, 0.8805, 0.6826),
    (755.0, 0.7754, 0.7046, 0.9468, 0.7989, 0.6514),
    (1426.1, 0.6818, 0.6421, 0.8340, 0.6510, 0.5999),
    (1929.4, 0.5888, 0.5748, 0.7479, 0.5012, 0.5312),
    (2493.2, 0.542248, 0.5237, 0.7024, 0.4673, 0.4756),
)
PROJECTIONS = (
    ("L14.q_proj", "14", "self_attn.q_proj"),
    ("L14.mlp.down_proj", "14", "mlp.down_proj"),
    ("L27.q_proj", "27", "self_attn.q_proj"),
    ("L27.mlp.down_proj", "27", "mlp.down_proj"),
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": DARK,
    "axes.edgecolor": "#9ba3ac",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "text.color": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "grid.color": "#dfe4e8",
    "grid.linewidth": 0.65,
    "legend.frameon": False,
    "legend.handlelength": 2.0,
}


class CurvaturePoint(NamedTuple):
    eps: float
    expected: float
    expected_sd: float
    realized: float
    realized_sd: float
    expected_samples: tuple[float, ...] = ()
    realized_samples: tuple[float, ...] = ()


def read_report(path):
    with path.open(encoding="utf-8") as report:
        return json.load(report)


def read_rungs(path):
    rungs = sorted(read_report(path)["rungs"], key=lambda rung: rung["tokens"])
    if not rungs:
        raise ValueError(f"No evaluation rungs in {path}")
    tokens_m = [rung["tokens"] / 1_000_000 for rung in rungs]
    hard_kl = [rung["eval"]["hard"]["sink_kl"] for rung in rungs]
    return tokens_m, hard_kl


def read_curvature(path):
    report = read_report(path)
    points = []
    for row in sorted(report["uniform"], key=lambda row: row["eps"]):
        eps = row["eps"]
        if eps <= 0:
            raise ValueError(f"Perturbation magnitude must be positive in {path}")
        seeds = row.get("per_seed", ())
        scale = 4.0 * eps
        if len(seeds) >= 2:
            expected_samples = tuple(seed["delta_kl"] / scale for seed in seeds)
            realized_samples = tuple(seed["kappa_ham"] for seed in seeds)
            point = CurvaturePoint(
                eps, mean(expected_samples), stdev(expected_samples),
                mean(realized_samples), stdev(realized_samples),
                expected_samples, realized_samples,
            )
        else:
            delta = row["summary"]["delta_kl"]
            realized = row["summary"]["kappa_ham"]
            point = CurvaturePoint(
                eps, delta["mean"] / scale, delta["std"] / scale,
                realized["mean"], realized["std"],
            )
        points.append(point)
    if not points:
        raise ValueError(f"No uniform perturbation measurements in {path}")
    return report["kl_base"]["overall"], points


def welch_test(first, second):
    """Compare the expected curvatures, subtracting the second mean from the first."""
    n_first = len(first.expected_samples)
    n_second = len(second.expected_samples)
    if min(n_first, n_second) < 2:
        return None, None

    first_var = first.expected_sd ** 2 / n_first
    second_var = second.expected_sd ** 2 / n_second
    variance = first_var + second_var
    if variance == 0:
        return None, None

    statistic = (first.expected - second.expected) / math.sqrt(variance)
    df = 1 / ((first_var / variance) ** 2 / (n_first - 1)
              + (second_var / variance) ** 2 / (n_second - 1))
    p_value = None if student_t is None else 2 * student_t.sf(abs(statistic), df)
    return statistic, p_value


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.65))
    fig.subplots_adjust(left=0.075, right=0.976, bottom=0.25, top=0.76, wspace=0.24)
    for ax in axes:
        ax.grid(axis="y")
    return fig, axes


def panel_title(ax, title):
    ax.figure.text(ax.get_position().x0, 0.955, title,
                   va="top", fontsize=11.5, fontweight="bold")


def panel_note(ax, note):
    ax.figure.text(ax.get_position().x0, 0.11, note,
                   va="top", fontsize=8.6, linespacing=1.45)


def panel_legend(ax, *, columns=2, handles=None):
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.025),
              ncol=columns, borderaxespad=0, fontsize=8.6, columnspacing=1.05)


def row_kl(report, pair):
    return report["comparisons_row_clustered"][pair]["macro"]["sink_kl"]


def gap_scaling(ax, inputs, bonsai, final, payload_bytes):
    milestones = (*COOLED_MILESTONES, (2946.1, final["overall"], *(final[d] for d in DOMAINS)))
    tokens, overall, *domains = zip(*milestones)
    ax.plot(tokens, overall, "o-", color=BLUE, lw=2.2, ms=5,
            label="4-domain mean", zorder=4)
    for values, (name, color, marker) in zip(domains, (
        ("C4", TEAL, "s"), ("WikiText-2", ORANGE, "^"),
        ("GSM8K", PURPLE, "D"), ("MMLU", GRAY, "v"),
    )):
        ax.plot(tokens, values, color=color, marker=marker, lw=1.3, ms=4, label=name)
    ax.axhline(bonsai["overall"], color=DARK, ls="--", lw=1,
               label=f"Bonsai overall ({bonsai['overall']:.4f})")
    ax.axhline(bonsai["c4_val"], color=TEAL, ls="--", lw=1,
               label=f"Bonsai C4 ({bonsai['c4_val']:.4f})")
    panel_title(ax, "A  Long-horizon cooled scaling")
    ax.set(xlabel="Cumulative training tokens (millions)", ylabel="Hard KL (nats)",
           xlim=(265, 3100), ylim=(0.425, 1.09))
    ax.set_xticks(tokens, [f"{token:,.1f}" for token in tokens])
    panel_legend(ax, columns=3)
    first_gap = overall[0] - bonsai["overall"]
    remaining_gap = final["overall"] - bonsai["overall"]
    gsm_share = (final["gsm8k_val"] - bonsai["gsm8k_val"]) / (len(DOMAINS) * remaining_gap)
    wt2 = read_report(inputs / "wave10-cooldown-120m-latest.ppl.json")["wt2_ppl"]
    wt2_bonsai = read_report(inputs / "ppl_bonsai17.json")["wt2_ppl"]
    # The 2048-window paired p-value is reported in Paper 1 Table 2b.
    panel_note(ax, f"Exact {payload_bytes:,}-byte payload. "
               f"{1 - remaining_gap / first_gap:.1%} of the 4-domain gap to Bonsai-1.7B-Q1_0 closed\n"
               f"({final['overall']:.4f} vs. {bonsai['overall']:.4f}). "
               f"{gsm_share:.1%} of the remaining gap sits in GSM8K.\n"
               f"2048-window WT2 PPL beats Bonsai ({wt2:.2f} vs. {wt2_bonsai:.2f}, p=0.0004).")


def hot_trunk_and_cooldown(ax, inputs, bonsai, hot, cool):
    hot_tokens, hot_kl = hot
    relative_tokens, cool_kl = cool
    boundary = hot_tokens[-1]
    cool_tokens = [token + boundary for token in relative_tokens]
    ax.axvspan(boundary, cool_tokens[-1], color=COOLDOWN, lw=0)
    ax.plot(hot_tokens, hot_kl, "o-", color=BLUE, ms=4.5, lw=1.9, label="Full-scope p=0 trunk")
    ax.plot(cool_tokens, cool_kl, "s-", color=TEAL, ms=4.5, lw=1.9,
            label=f"{relative_tokens[-1]:.2f}M cooldown")
    # The two boundary measurements bracket scale recentering.
    ax.plot([boundary, boundary], [hot_kl[-1], cool_kl[0]], color=TEAL, lw=1.5)
    prior = hot_kl[0]
    ax.axhline(prior, color=GRAY, ls="--", lw=1, label=f"W9 cooled ({prior:.4f})")
    ax.axhline(bonsai, color=DARK, ls="--", lw=1, label=f"Bonsai-1.7B ({bonsai:.4f})")
    best_hot = min(zip(hot_kl[1:], hot_tokens[1:]))
    ax.annotate(f"{best_hot[0]:.4f}", (best_hot[1], best_hot[0]), xytext=(0, -15),
                textcoords="offset points", ha="center", color=BLUE, fontsize=8.5)
    panel_title(ax, "B  Full-scope p=0 trunk and cooldown")
    ax.set(xlabel="Training tokens since trunk start (millions)", ylabel="Hard KL (nats)",
           xlim=(-17, cool_tokens[-1] + 18), ylim=(0.49, 0.67))
    ax.set_xticks([0, 100, 200, boundary, cool_tokens[-1]],
                  ["0", "100", "200", f"{boundary:.2f}", f"{cool_tokens[-1]:.2f}"])
    panel_legend(ax)
    stats = row_kl(read_report(inputs / "v3_manifests/paired_ci_w10_w9_bonsai.json"),
                   "w10_cool120:w9_cool120")
    low, high = stats["ci95"]
    panel_note(ax, f"Hot to cooled KL {cool_kl[0]:.4f} → {cool_kl[-1]:.4f} "
               f"(cooldown Δ {cool_kl[-1] - cool_kl[0]:+.4f}).\n"
               f"{stats['estimate']:+.4f} vs. W9_cool120 "
               f"(row-clustered 95% CI [{low:+.4f}, {high:+.4f}]).")


def figure_one(inputs):
    fig, (left, right) = panels()
    bonsai = read_report(inputs / "m1b-bonsai.json")["kl_base"]
    final = read_report(inputs / "m1b-w10-cool120.json")["kl_base"]
    hot_path = inputs / "wave10-diverse-ddp.json"
    payload = read_report(hot_path)["byte_census"]["total_bytes"]
    gap_scaling(left, inputs, bonsai, final, payload)
    hot_trunk_and_cooldown(right, inputs, bonsai["overall"], read_rungs(hot_path),
                           read_rungs(inputs / "wave10-cooldown-120m.json"))
    return fig


def read_ghost_projections(path):
    layers = read_report(path)["ns5_ghost"]["projections"]
    projections = []
    for label, layer, name in PROJECTIONS:
        projection = layers.get(layer, {}).get(name, {})
        if not isinstance(projection.get("bucket_alignment"), dict):
            raise ValueError(f"{path}: missing bucket_alignment for {label}. "
                             "Generate a receipt with the updated diag_h32_closedloop.py.")
        projections.append(projection)
    return projections


def polar_hole_punching(ax, projections, metric="weighted_ste_cos"):
    alignments = [p["bucket_alignment"] for p in projections]
    if metric not in ("weighted_ste_cos", "weighted_cos", "grad_cos"):
        raise ValueError(f"Unsupported alignment metric {metric!r}")
    plotted_metric = metric
    if metric in ("weighted_ste_cos", "weighted_cos") and not any(
        metric in alignment[variant][bucket]
        for alignment in alignments
        for variant in ("p0", "p1", "sat02")
        for bucket in ("dead", "q1", "q4")
    ):
        plotted_metric = "grad_cos"
    negative_q1 = sum(value is not None and value < 0
                      for value in (a["p1"]["q1"].get(plotted_metric) for a in alignments))
    inflation = max((p["dead_ns5_energy_frac_sat02"] / p["dead_ns5_energy_frac_p0"]
                     for p in projections if p["dead_ns5_energy_frac_p0"]
                     and p["dead_ns5_energy_frac_sat02"] is not None), default=None)
    sign_agreements = [a["p0"][bucket]["sign_agree"]
                       for a in alignments for bucket in ("dead", "q1", "q4")]
    sign_agreements = [value for value in sign_agreements if value is not None]
    energy_ratio = f"{inflation:.2f}x" if inflation is not None else "undefined"
    sign_range = (f"{min(sign_agreements):.1%}–{max(sign_agreements):.1%}"
                  if sign_agreements else "undefined")

    ax.axhspan(-1, 0, color=ASCENT, lw=0)
    ax.axhline(0, color=DARK, lw=1.1, zorder=3)
    positions = range(len(PROJECTIONS))
    width = 0.19
    for index, (variant, bucket, label, color) in enumerate((
        ("p0", "q1", "p=0 (Q1)", BLUE), ("p1", "q1", "p=1 (Q1)", ORANGE),
        ("p1", "dead", "p=1 (DEAD)", PURPLE), ("sat02", "dead", "sat02 (DEAD)", RED),
    )):
        values = [a[variant][bucket].get(plotted_metric) for a in alignments]
        heights = [value if value is not None else math.nan for value in values]
        ax.bar([pos + (index - 1.5) * width for pos in positions], heights,
               width=width * 0.91, color=color, label=label)
    if plotted_metric == "grad_cos":
        ylabel = r"Unweighted direction cosine $\cos(G_{\mathrm{eff}}, \mathrm{NS5}(\cdot))$"
        annotation = "Unweighted direction reversal (< 0)"
        alignment_name = "unweighted direction cosine"
    elif plotted_metric == "weighted_cos":
        ylabel = r"Scale-metric STE cosine"
        annotation = "Fixed-scale STE ascent (< 0)"
        alignment_name = "scale-metric STE cosine"
    else:
        ylabel = r"Scale-weighted STE alignment $\cos(a \odot G_{\mathrm{eff}}, \mathrm{NS5}(\cdot))$"
        annotation = "Fixed-scale STE ascent (< 0)"
        alignment_name = "scale-weighted STE alignment"
    ax.text(0.98, 0.04, annotation, transform=ax.transAxes,
            ha="right", va="bottom", color=RED, fontsize=8.5)
    ax.set_xticks(positions, [label for label, *_ in PROJECTIONS])
    ax.set(ylabel=ylabel, ylim=(-1, 1), yticks=[-1, -0.5, 0, 0.5, 1])
    panel_title(ax, "A  Empirical Polar Hole-Punching (Corollary 1)")
    panel_legend(ax, columns=4)
    panel_note(ax, f"Standard p=1 yields negative Q1 {alignment_name} on "
               f"{negative_q1}/{len(projections)} projections.\n"
               f"Max dead-block NS5 energy ratio (sat02 / p=0) is {energy_ratio}.\n"
               f"p=0 sign agreement across DEAD, Q1, and Q4 is {sign_range}.")


def quartile_summary(report):
    arms = report["quartile_audit"]["arms"]
    p0, p1 = (arms[name] for name in ("p0", "p1"))
    ratios = []
    for layer in report["quartile_audit"]["settings"]["quartile_layers"]:
        left = p0["layers"][str(layer)]["projections"]
        right = p1["layers"][str(layer)]["projections"]
        ratios.extend(right[name]["q4_over_q1_flip_ratio"] / left[name]["q4_over_q1_flip_ratio"]
                      for name in left)
    return p0["body_flip_frac"], p1["body_flip_frac"], ratios


def controlled_trajectories(ax, inputs):
    tokens, p0 = read_rungs(inputs / "p1v3-ctrl-p0-33m.json")
    p1_tokens, p1 = read_rungs(inputs / "p1v3-ctrl-p1-33m.json")
    if tokens != p1_tokens or len(tokens) != 5:
        raise ValueError("The controlled arms require the same five evaluation rungs")
    shade = ax.axvspan(tokens[2], tokens[-1], color=COOLDOWN, lw=0)
    line0, = ax.plot(tokens, p0, "o-", color=BLUE, lw=1.9, ms=5, label="p=0 (all projections)")
    line1, = ax.plot(tokens, p1, "s-", color=ORANGE, lw=1.9, ms=5, label="p=1 (standard STE)")
    stats_report = read_report(inputs / "p1v3-ctrl-33m-paired-ci.json")
    stats = row_kl(stats_report, "p0:p1")
    low, high = stats["ci95"]
    rows_per_domain = stats_report["window_counts"][DOMAINS[0]] // (
        stats_report["bootstrap_row_clustered"]["windows_per_row"][DOMAINS[0]]
    )
    ax.annotate("", xy=(tokens[-1], p0[-1]), xytext=(tokens[-1], p1[-1]),
                arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.0,
                                shrinkA=5, shrinkB=5))
    ax.annotate(f"{stats['estimate']:+.5f}", (tokens[-1], (p0[-1] + p1[-1]) / 2),
                xytext=(5, 0), textcoords="offset points", ha="left",
                va="center", color=DARK, fontsize=9)
    ax.set(xlabel="Training tokens (millions)", ylabel="Hard KL (nats)",
           xlim=(-1.25, tokens[-1] + 5.5))
    ax.set_xticks(tokens, [f"R{i}\n{token:.2f}" if i else "R0\n0"
                           for i, token in enumerate(tokens)])
    panel_title(ax, "B  Controlled 33.55M single-factor p=0 vs. p=1")
    panel_legend(ax, columns=3, handles=[line0, line1, Patch(facecolor=shade.get_facecolor(),
                                                           label="WSD cooldown")])
    audit = read_report(inputs / "p1v3-ctrl-33m-quartile-audit.json")
    flip0, flip1, ratios = quartile_summary(audit)
    panel_note(ax, f"Cooled Δ {stats['estimate']:+.5f} nats "
               f"({rows_per_domain}-row CI [{low:+.5f}, {high:+.5f}], {stats['rows_won']}/{stats['n_rows']} rows,\n"
               f"p_flip={stats['p_sign_flip']:.5f}). Matched body flips ({flip0:.2%} vs. {flip1:.2%}).\n"
               f"Q4/Q1 flip starvation fell {min(ratios):.2f}×–{max(ratios):.2f}× "
               f"on {sum(r > 1 for r in ratios)}/{len(ratios)} projections.")


def figure_two(inputs, ghost_json=None, alignment_metric="weighted_ste_cos"):
    if ghost_json is None:
        ghost_json = inputs / GHOST_REPORT
        legacy = inputs / LEGACY_GHOST_REPORT
        if not ghost_json.is_file() and legacy.is_file():
            ghost_json = legacy
    projections = read_ghost_projections(ghost_json)
    fig, (left, right) = panels()
    polar_hole_punching(left, projections, metric=alignment_metric)
    controlled_trajectories(right, inputs)
    return fig


def hamming_curvature(ax, inputs):
    models = (
        ("m1b-w10-cool120.json", "W10 cooled", BLUE, "o"),
        ("m1b-w9-cool120.json", "W9 cooled", TEAL, "s"),
        ("m1b-w8b-r9.json", "Earlier cooled", PURPLE, "D"),
        ("m1b-bonsai.json", "Bonsai-1.7B", ORANGE, "^"),
    )
    handles = []
    at_one_percent = {}
    for index, (filename, label, color, marker) in enumerate(models):
        base, points = read_curvature(inputs / filename)
        offset = (index - 1.5) * 0.052
        x = [100 * point.eps + offset for point in points]
        label = f"{label} (KL {base:.4f})"
        filled = ax.errorbar([v - 0.012 for v in x], [p.expected for p in points],
                             yerr=[p.expected_sd for p in points], fmt=f"{marker}-",
                             color=color, lw=1.25, ms=4.3, elinewidth=0.9,
                             capsize=1.3, label=label, zorder=4)
        filled.lines[0].set_label(label)
        handles.append(filled.lines[0])
        ax.errorbar([v + 0.012 for v in x], [p.realized for p in points],
                    yerr=[p.realized_sd for p in points], fmt=marker, color=color,
                    mfc="white", mew=0.95, ms=4.3, elinewidth=0.9, capsize=1.3, zorder=3)
        at_one_percent[filename] = next(p for p in points if math.isclose(p.eps, 0.01))
    panel_title(ax, r"A  Baldassi Hamming curvature ($\bar{\kappa}$ vs. realized $\kappa$)")
    ax.set(xlabel=r"Weight-flip probability $\epsilon$", ylabel="Curvature (nats)", xlim=(-0.03, 1.14))
    ax.set_xticks([0.1, 0.5, 1.0], ["0.1%", "0.5%", "1.0%"])
    panel_legend(ax, handles=handles)

    cooled = at_one_percent[models[0][0]]
    bonsai = at_one_percent[models[-1][0]]
    statistic, p_value = welch_test(bonsai, cooled)
    note = (r"Filled $\overline{\kappa}=\Delta\mathrm{KL}/(4\epsilon)$, open realized $\kappa_{\mathrm{Ham}}$."
            " Error bars show sample SD (n=3).\n"
            f"At 1.0%: {cooled.expected:.3f} ± {cooled.expected_sd:.3f} vs. "
            f"{bonsai.expected:.3f} ± {bonsai.expected_sd:.3f} (W10 vs. Bonsai).")
    if statistic is not None:
        note += f"\nWelch t={statistic:.2f}"
        if p_value is not None:
            note += f", p={p_value:.2e}"
        note += "."
    panel_note(ax, note)


def tied_vocabulary(ax, inputs, allow_missing_slot2):
    panel_title(ax, "B  Clean-slate tied-vocabulary basis ablation")
    paths = [inputs / name for name in SLOT2_REPORTS]
    if allow_missing_slot2 and not all(path.is_file() for path in paths):
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Both tied-vocabulary receipts are required.",
                transform=ax.transAxes, ha="center", va="center")
        return
    unrotated, rotated = [read_rungs(path) for path in paths]
    ax.plot(*unrotated, "o-", color=BLUE, lw=1.9, ms=5, label="Unrotated")
    ax.plot(*rotated, "s--", color=ORANGE, lw=1.7, ms=4, label="Hadamard (QuaRot-R1)")
    ax.set(xlabel="Training tokens (millions)", ylabel="Hard KL (nats, log scale)",
           yscale="log")
    ticks = unrotated[0]
    ax.set_xticks(ticks, ["0" if token == 0 else f"{token:.2f}" for token in ticks])
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 8, 12]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(NullLocator())
    panel_legend(ax)
    left, right = (dict(zip(*run)) for run in (unrotated, rotated))
    matched = sorted(left.keys() & right.keys())
    first, last = matched[0], matched[-1]
    wins = sum(left[t] < right[t] for t in matched)
    panel_note(ax, f"Unrotated {left[first]:.2f} → {left[last]:.4f}. "
               f"Hadamard {right[first]:.2f} → {right[last]:.4f}.\n"
               f"Unrotated wins {wins}/{len(matched)} matched rungs through {last:.2f}M tokens.")


def figure_three(inputs, allow_missing_slot2=False):
    fig, (left, right) = panels()
    hamming_curvature(left, inputs)
    tied_vocabulary(right, inputs, allow_missing_slot2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", "--outputs-dir", type=Path, required=True,
                        help="Directory containing the JSON receipts.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Destination for figure-1.png through figure-3.png.")
    parser.add_argument("--ghost-json", type=Path,
                        help="Path to a ghost diagnostic receipt containing bucket_alignment.")
    parser.add_argument("--alignment-metric", choices=("weighted_ste_cos", "weighted_cos", "grad_cos"),
                        default="weighted_ste_cos",
                        help="Alignment plotted in Figure 2A (default: weighted_ste_cos).")
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution (default: 180).")
    parser.add_argument("--allow-missing-slot2", action="store_true",
                        help="Show a placeholder if either tied-vocabulary receipt is absent.")
    args = parser.parse_args()
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = (
            figure_one(args.inputs_dir),
            figure_two(args.inputs_dir, args.ghost_json, args.alignment_metric),
            figure_three(args.inputs_dir, args.allow_missing_slot2),
        )
        for number, fig in enumerate(figures, start=1):
            try:
                with BytesIO() as raster:
                    fig.savefig(raster, format="png", dpi=args.dpi, facecolor="white")
                    raster.seek(0)
                    with Image.open(raster) as full_color:
                        # Preserve the 180 dpi raster and compact its limited chart palette.
                        indexed = full_color.convert("RGB").quantize(colors=64, dither=0)
                        indexed.save(args.out_dir / f"figure-{number}.png", dpi=(args.dpi, args.dpi),
                                     optimize=True)
            finally:
                plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
