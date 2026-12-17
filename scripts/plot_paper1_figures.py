"""Render the three paper figures from the accompanying JSON reports."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator, StrMethodFormatter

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
BONSAI_KL = 0.5033
BONSAI_C4 = 0.5331
TRUNK_TOKENS_M = 503.31648
ABLATION_TOKENS_M = 16.777216
SLOT2_REPORTS = ("pb-slot2-unrot-16m.json", "pb-slot2-rot-16m.json")
SLOT3A_REPORTS = ("pb-slot3a-all-16m.json", "pb-slot3a-mlp-16m.json")
GAUGE_NSR_REPORT = "diag-gauge-nsr-w9cool120-vs-bonsai.json"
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
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.subplots_adjust(left=0.080, right=0.975, bottom=0.268, top=0.845, wspace=0.27)
    for ax in axes:
        ax.grid(axis="y")
    return fig, axes


def panel_note(ax, text):
    ax.figure.text(
        ax.get_position().x0, 0.042, text, va="bottom", linespacing=1.35,
    )


def gap_scaling(ax):
    # The verified cross-run milestones are tabulated in the paper.
    tokens = [402.7, 755.0, 1426.1, 1929.4, 2493.2]
    overall = [0.8421, 0.7754, 0.6818, 0.5888, 0.542248]
    domain_tokens = tokens
    c4 = [0.7642, 0.7046, 0.6421, 0.5748, 0.5237]
    domains = (
        ("C4", c4, TEAL, "s"),
        ("WikiText-2", [1.0410, 0.9468, 0.8340, 0.7479, 0.7024], ORANGE, "^"),
        ("GSM8K", [0.8805, 0.7989, 0.6510, 0.5012, 0.4673], PURPLE, "D"),
        ("MMLU", [0.6826, 0.6514, 0.5999, 0.5312, 0.4756], GRAY, "v"),
    )
    ax.plot(tokens, overall, color=BLUE, marker="o", lw=2.5, ms=5.5,
            label="4-domain mean", zorder=4)
    for label, values, color, marker in domains:
        ax.plot(domain_tokens, values, color=color, marker=marker, lw=1.3, ms=4.5,
                label=label)
    ax.axhline(BONSAI_KL, color="black", ls="--", lw=1.1, label="Bonsai overall")
    ax.axhline(BONSAI_C4, color=TEAL, ls=":", lw=1.1, label="Bonsai C4")
    ax.set_title("A  Long-horizon cooled scaling", loc="left", pad=25)
    ax.text(0, 1.035, "Exact payload of 242,357,152 bytes", transform=ax.transAxes)
    ax.set(xlabel="Cumulative training tokens (millions)", ylabel="Hard KL (nats)",
           xlim=(315, 2585), ylim=(0.43, 1.12))
    ax.set_xticks([500, 1000, 1500, 2000, 2500])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0)
    gap_closed = (overall[0] - overall[-1]) / (overall[0] - BONSAI_KL)
    panel_note(ax, f"{gap_closed:.1%} of the 4-domain gap to Bonsai-1.7B-Q1_0 closed.\n"
                   f"Final C4 KL reached parity with Bonsai ({c4[-1]:.4f} vs. 0.5332, 23/32 wins).")


def hot_trunk_and_cooldown(ax, outputs_dir, slot3a_optional):
    hot_tokens, hot_kl = read_rungs(outputs_dir / "wave9-diverse-ddp.json")
    cool_tokens, cool_kl = read_rungs(outputs_dir / "wave9-cooldown-120m.json")
    cool_tokens = [tokens + TRUNK_TOKENS_M for tokens in cool_tokens]
    cool_end = cool_tokens[-1]
    ax.axvspan(TRUNK_TOKENS_M, cool_end, color=TEAL, alpha=0.09, lw=0)
    ax.plot(hot_tokens, hot_kl, "o-", color=BLUE, ms=4.5, lw=2)
    ax.plot(cool_tokens, cool_kl, "s-", color=TEAL, ms=4.5, lw=2)
    # Recentring produced two measurements at the phase boundary.
    ax.plot([hot_tokens[-1], cool_tokens[0]], [hot_kl[-1], cool_kl[0]], color=TEAL)
    ax.axhline(0.6724, color=GRAY, ls=":", lw=1.2, label=r"Prior $p=1$ trunk (0.6724)")
    ax.axhline(BONSAI_KL, color="black", ls="--", lw=1.1,
               label="Bonsai-1.7B (0.5033)")

    cooldown_delta = cool_kl[-1] - cool_kl[0]
    note = (f"Hot to cooled KL  {hot_kl[-1]:.4f} → {cool_kl[-1]:.4f} "
            f"(cooldown Δ {cooldown_delta:+.4f})")
    slot3a_paths = [outputs_dir / name for name in SLOT3A_REPORTS]
    plot_end = cool_end
    if slot3a_optional and all(path.is_file() for path in slot3a_paths):
        endpoints = []
        complete = True
        for path, scope, color, marker, size in zip(
            slot3a_paths, ("all", "mlp"), (PURPLE, ORANGE), ("D", "+"), (7.5, 5.5)
        ):
            tokens, values = read_rungs(path)
            endpoint_x = cool_end + tokens[-1]
            plot_end = max(plot_end, endpoint_x)
            complete = complete and tokens[-1] == ABLATION_TOKENS_M
            ax.plot(endpoint_x, values[-1], marker=marker, color=color,
                    ms=size, mfc="none", mew=1.2, zorder=5)
            endpoints.append(f"{scope} {values[-1]:.4f}")
        status = "final" if complete else "latest"
        note += f"\nBulk-release tail {status} KL   ◇ {endpoints[0]}    + {endpoints[1]}"

    ax.set_title("B  Hot trunk and Tikhonov cooldown", loc="left", pad=25)
    ax.text(0, 1.035, r"503.3M hot trunk from 1,869M ($p=0$ MLP, $c=0$) + 120.85M ($c=1.0$)",
            transform=ax.transAxes)
    ax.set(xlabel="Training tokens since trunk start (millions)",
           ylabel="Hard KL (nats)", xlim=(-14, plot_end + 20))
    ax.set_xticks([0, 100, 200, 300, 400, 500, cool_end],
                  ["0", "100", "200", "300", "400", "500", f"{cool_end:.1f}"])
    ax.margins(y=0.32)
    ax.legend(loc="upper right")
    panel_note(ax, note)


def figure_one(outputs_dir, slot3a_optional):
    fig, (left, right) = panels()
    gap_scaling(left)
    hot_trunk_and_cooldown(right, outputs_dir, slot3a_optional)
    return fig


def attention_rescue(ax):
    matrices = ["L0.q", "L14.q", "L27.q", "L27.k", "L14.o", "L14.down\n(control)"]
    positions = range(len(matrices))
    width = 0.43
    for offset, values, color, label in (
        (-width / 2, [19.74, 4.37, 18.41, 17.01, 2.75, 1.64], ORANGE,
         r"MLP-only $p=0$ ($p=1$ on attention)"),
        (width / 2, [6.23, 2.22, 6.10, 5.29, 1.70, 1.63], BLUE,
         r"All-projection $p=0$"),
    ):
        bars = ax.bar([x + offset for x in positions], values, width, color=color,
                      edgecolor="white", linewidth=0.6, label=label)
        labels = ax.bar_label(bars, fmt="%.2f", padding=3)
        # The control values are nearly identical, so give their labels more space.
        labels[-1].set_x(-2 if offset < 0 else 2)
    ax.set_xticks(positions, matrices)
    ax.set_title("A  Theorem 1 attention rescue", loc="left", pad=25)
    ax.text(0, 1.035, "16.78M-token matched ablation", transform=ax.transAxes)
    ax.set(ylabel=r"Sign-flip starvation ratio $Q_4/Q_1$", ylim=(0, 25.5))
    ax.legend(loc="upper center", ncol=1)
    panel_note(ax, r"$R^2_{\mathrm{head}}$  0.0449 vs. 0.0450  (no change in inter-head tilt)"
                   "\nGSM8K result-digit KL fell 7.5% (0.2335 → 0.2160).")


def _legacy_activation_nsr(ax):
    layers = ["L0", "L14", "L27"]
    positions = range(len(layers))
    width = 0.20
    series = (
        ("Bonsai down", [1.116, 1.104, 1.442], TEAL, "//"),
        (r"Cooled down ($p=0$)", [1.097, 1.081, 1.337], TEAL, ""),
        ("Bonsai query", [1.484, 1.135, 1.200], ORANGE, "//"),
        (r"Cooled query ($p=1$)", [3.265, 2.955, 3.990], ORANGE, ""),
    )
    for i, (label, values, color, hatch) in enumerate(series):
        offset = (i - 1.5) * width
        ax.bar([x + offset for x in positions], values, width * 0.9,
               color="white" if hatch else color, edgecolor=color, hatch=hatch,
               linewidth=1, label=label)
    ax.set_xticks(positions, layers)
    ax.set_title("B  Layerwise activation noise-to-signal ratio", loc="left", pad=25)
    ax.text(0, 1.035, "Bonsai-1.7B and the cooled checkpoint (KL 0.5422)",
            transform=ax.transAxes)
    ax.set(xlabel="Layer", ylabel="Activation NSR", ylim=(0, 5.15))
    handles, labels = ax.get_legend_handles_labels()
    order = (0, 2, 1, 3)
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper left", ncol=2, columnspacing=1.1)
    panel_note(ax, "Cooled vs. Bonsai   Down lower on 3/3, query 2.2–3.3× higher\n"
                   r"At 16.78M, all-projection $p=0$ lowers query NSR on all three layers."
                   "\n"
                   "3.104 → 3.065   /   3.025 → 3.004   /   4.029 → 3.956")


def _gauge_activation_nsr(ax, report):
    candidates = (
        ("w9_cool120", "w9_cool120 (p=1 q/k, p=0 down)", ORANGE),
        ("bonsai", "Bonsai-1.7B", TEAL),
        ("rtn_rot", "RTN_rot", PURPLE),
    )
    projections = ("q_proj", "k_proj", "down_proj")
    layers = tuple(sorted(report["layers"], key=int))
    groups = [(layer, projection) for layer in layers for projection in projections]
    positions = range(len(groups))
    width = 0.23
    for index, (key, label, color) in enumerate(candidates):
        values = []
        for layer, projection in groups:
            metrics = report["layers"][layer]["candidates"][key][projection]
            metric_name = "nsr_act_per_head" if projection in ("q_proj", "k_proj") else "nsr_act"
            values.append(metrics[metric_name])
        offset = (index - 1) * width
        ax.bar([position + offset for position in positions], values, width=width * 0.9,
               color=color, edgecolor="white", linewidth=0.5, label=label)

    labels = [f"L{layer}\n{projection.removesuffix('_proj')}" for layer, projection in groups]
    ax.set_xticks(list(positions), labels)
    ax.set_title("B  Gauge-invariant activation noise-to-signal ratio", loc="left", pad=25)
    ax.text(0, 1.035, "Per-head q/k metrics and global down-projection isotropy",
            transform=ax.transAxes)
    ax.set(xlabel="Layer and projection", ylabel="Activation NSR")
    max_bar = max((bar.get_height() for bar in ax.patches), default=0)
    ax.set_ylim(0, max(4.65, max_bar * 1.24))
    ax.legend(loc="upper left", ncol=3, fontsize=9, handlelength=1.2, columnspacing=0.6)

    l27 = report["layers"].get("27")
    note = "q/k bars use per-head NSR. Down bars use global NSR."
    if l27 is not None:
        w9 = l27["candidates"].get("w9_cool120", {})
        bonsai = l27["candidates"].get("bonsai", {})
        q_w9 = w9.get("q_proj", {}).get("post_norm_unit_cos")
        q_bonsai = bonsai.get("q_proj", {}).get("post_norm_unit_cos")
        k_w9 = w9.get("k_proj", {}).get("post_norm_unit_cos")
        k_bonsai = bonsai.get("k_proj", {}).get("post_norm_unit_cos")
        if None not in (q_w9, q_bonsai, k_w9, k_bonsai):
            note += (f"\nL27 post-q_norm cosine  {q_w9:.3f} vs. {q_bonsai:.3f}"
                     f"   |   post-k_norm cosine  {k_w9:.3f} vs. {k_bonsai:.3f}"
                     " (w9_cool120 vs. Bonsai-1.7B)")
    panel_note(ax, note)


def activation_nsr(ax, inputs_dir=None, gauge_nsr_json=None):
    gauge_path = gauge_nsr_json
    if gauge_path is None and inputs_dir is not None:
        gauge_path = Path(inputs_dir) / GAUGE_NSR_REPORT
    elif gauge_path is not None:
        gauge_path = Path(gauge_path)
    if gauge_path is not None and gauge_path.is_file():
        _gauge_activation_nsr(ax, read_report(gauge_path))
        return
    _legacy_activation_nsr(ax)


def figure_two(inputs_dir=None, gauge_nsr_json=None):
    fig, (left, right) = panels()
    attention_rescue(left)
    activation_nsr(right, inputs_dir, gauge_nsr_json)
    return fig


def hamming_curvature(ax, outputs_dir):
    models = (
        ("m1b-w9-cool120.json", "120.85M cooled", "+3.30 bits/group", BLUE, "o", 0.030),
        ("m1b-w8b-r9.json", "Earlier cooled", "+3.05 bits/group", TEAL, "s", 0.046),
        ("m1b-bonsai.json", "Bonsai-1.7B", "ref. range", ORANGE, "^", 0.062),
    )
    at_one_percent = {}
    seed_counts = set()
    for filename, label, entropy_label, color, marker, offset in models:
        base, points = read_curvature(outputs_dir / filename)
        seed_counts.update(len(point.expected_samples) for point in points)
        percents = [100 * point.eps for point in points]
        ax.errorbar(
            percents, [point.expected for point in points],
            yerr=[point.expected_sd for point in points],
            fmt=f"{marker}-", color=color, lw=1.6, ms=5, elinewidth=1, capsize=2.5,
            label=f"{label}  (KL {base:.4f}, {entropy_label})", zorder=4,
        )
        ax.errorbar(
            [percent + offset for percent in percents], [point.realized for point in points],
            yerr=[point.realized_sd for point in points],
            fmt=marker, color=color, mfc="none", mew=1.1, ms=5, elinewidth=0.8,
            capsize=2, alpha=0.58, zorder=3,
        )
        for point in points:
            if math.isclose(point.eps, 0.01):
                at_one_percent[filename] = point

    ax.set_title("A  Gauge-invariant Baldassi Hamming curvature", loc="left", pad=25)
    ax.text(0, 1.035, "Uniform body flips and learned MLP scale entropy",
            transform=ax.transAxes)
    ax.set(xlabel=r"Weight-flip probability $\epsilon$", ylabel="Curvature (nats)")
    ax.set_xticks([0.1, 0.5, 1.0])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f%%"))
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.40 * (high - low))
    ax.legend(loc="upper left")

    if seed_counts == {0}:
        uncertainty = "±1 reported SD"
    elif 0 in seed_counts:
        uncertainty = "±1 SD, sample SD where available"
    elif len(seed_counts) == 1:
        uncertainty = f"±1 sample SD, n={min(seed_counts)}"
    else:
        uncertainty = "±1 sample SD"
    note = (r"Filled: $\Delta\mathrm{KL}/(4\epsilon)$, open: realized $\kappa_{\mathrm{Ham}}$"
            f" ({uncertainty}).")
    cooled = at_one_percent.get(models[0][0])
    bonsai = at_one_percent.get(models[-1][0])
    if cooled is not None and bonsai is not None:
        comparison = (f"At 1.0%: {cooled.expected:.3f} ± {cooled.expected_sd:.3f} vs. "
                      f"{bonsai.expected:.3f} ± {bonsai.expected_sd:.3f}")
        statistic, p_value = welch_test(bonsai, cooled)
        if statistic is not None:
            welch = f"Welch t={statistic:.2f}"
            if p_value is not None:
                welch += f", p={p_value:.2e}"
            n_cooled = len(cooled.expected_samples)
            n_bonsai = len(bonsai.expected_samples)
            counts = str(n_cooled) if n_cooled == n_bonsai else f"{n_cooled}, {n_bonsai}"
            comparison += f" ({welch}, n={counts})"
        note += f"\n{comparison}."
    note += "\n" + r"$H_{0.05}(\mathrm{MLP})$  5.78 vs. 2.47 bits/group (cooled vs. Bonsai)."
    panel_note(ax, note)


def tied_vocabulary(ax, outputs_dir, allow_missing_slot2):
    ax.set_title("B  Clean-slate tied-vocabulary basis ablation", loc="left", pad=25)
    ax.text(0, 1.035, r"Tied vocabulary from $t=0$, $p=0$ on all projections",
            transform=ax.transAxes)
    paths = [outputs_dir / name for name in SLOT2_REPORTS]
    if allow_missing_slot2 and not all(path.is_file() for path in paths):
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Tied-vocabulary results unavailable\n"
                "Both ablation reports are required.", transform=ax.transAxes,
                ha="center", va="center", fontsize=11, linespacing=1.6, color=GRAY)
        return

    unrotated, rotated = [read_rungs(path) for path in paths]
    ax.plot(*unrotated, "o-", color=BLUE, lw=2, ms=5, label="Unrotated")
    ax.plot(*rotated, "s--", color=ORANGE, lw=1.8, ms=5, label="Hadamard (QuaRot-R1)")
    ax.set(xlabel="Training tokens (millions)", ylabel="Hard KL (nats, log scale)",
           yscale="log")
    ax.set_xticks([0, 4.194304, 8.388608, 12.582912, ABLATION_TOKENS_M],
                  ["0", "4.19", "8.39", "12.58", "16.78"])
    ax.yaxis.set_major_locator(FixedLocator([0.8, 1, 1.5, 2, 3, 5, 8, 12]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper right")
    unrotated_by_token = dict(zip(*unrotated))
    rotated_by_token = dict(zip(*rotated))
    last_matched = max(unrotated_by_token.keys() & rotated_by_token.keys())
    unrotated_kl = unrotated_by_token[last_matched]
    rotated_kl = rotated_by_token[last_matched]
    delta = rotated_kl - unrotated_kl
    status = "Final" if last_matched == ABLATION_TOKENS_M else "Latest matched"
    panel_note(ax, f"Initial KL  {unrotated_by_token[0]:.2f} unrotated, {rotated_by_token[0]:.2f} QuaRot-R1\n"
                   f"{status} KL at {last_matched:.2f}M  {unrotated_kl:.4f} vs. {rotated_kl:.4f}\n"
                   f"ΔKL (QuaRot-R1 − unrotated)  {delta:+.4f}")


def figure_three(outputs_dir, allow_missing_slot2):
    fig, (left, right) = panels()
    hamming_curvature(left, outputs_dir)
    tied_vocabulary(right, outputs_dir, allow_missing_slot2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path,
                        help="Directory containing the raw JSON reports.")
    parser.add_argument("--outputs-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Destination for figure-1.png through figure-3.png.")
    parser.add_argument("--gauge-nsr-json", type=Path,
                        help="Optional gauge report, defaulting to the inputs directory.")
    parser.add_argument("--dpi", type=int, default=200,
                        help="PNG resolution in dots per inch (default: 200).")
    parser.add_argument("--allow-missing-slot2", action="store_true",
                        help="Show a placeholder if either tied-vocabulary report is absent.")
    parser.add_argument("--slot3a-optional", action=argparse.BooleanOptionalAction,
                        default=True, help="Show bulk-release endpoints when both reports exist.")
    args = parser.parse_args()
    inputs_dir = args.inputs_dir or args.outputs_dir
    if inputs_dir is None:
        parser.error("--inputs-dir is required")
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    gauge_nsr_json = args.gauge_nsr_json or inputs_dir / GAUGE_NSR_REPORT

    with plt.rc_context(STYLE):
        figures = (
            figure_one(inputs_dir, args.slot3a_optional),
            figure_two(inputs_dir, gauge_nsr_json),
            figure_three(inputs_dir, args.allow_missing_slot2),
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for number, fig in enumerate(figures, start=1):
            fig.savefig(args.out_dir / f"figure-{number}.png", dpi=args.dpi,
                        bbox_inches="tight", pad_inches=0.08)
            plt.close(fig)


if __name__ == "__main__":
    main()
