"""Test the figure CLI, bucket alignment, and curvature using synthetic JSON reports."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

if __package__:
    from . import plot_paper1_figures as plot
else:
    import plot_paper1_figures as plot


PLOT_SCRIPT = Path(__file__).with_name("plot_paper1_figures.py").resolve()
DOMAINS = ("c4_val", "wikitext2_val", "gsm8k_val", "mmlu_val")
SLOT2_REPORTS = ("pb-slot2-unrot-16m.json", "pb-slot2-rot-16m.json")
GHOST_REPORT = "diag-h32-ns5-ghost-w10cool120.json"
LEGACY_GHOST_REPORT = "diag-h32-ns5-ghost-w10r2.json"


def rung_report(points):
    return {
        "rungs": [
            {
                "tokens": tokens,
                "steps": tokens // 32768,
                "eval": {
                    "hard": {
                        "sink_kl": kl,
                        "c4_ppl": 32.0,
                        "wt2_ppl": 24.0,
                        "body_flip_frac": 0.18,
                        "by_domain": {domain: {"sink_kl": kl} for domain in DOMAINS},
                    },
                },
            }
            for tokens, kl in points
        ],
    }


def curvature_report(base, means, deviations):
    # The summaries store population SD, as in the original reports.
    offsets = (-math.sqrt(1.5), 0.0, math.sqrt(1.5))
    return {
        "kl_base": {"overall": base},
        "uniform": [
            {
                "eps": eps,
                "per_seed": [
                    {
                        "seed": seed,
                        "delta_kl": (mean + sd * offset) * 4 * eps,
                        "kappa_ham": mean + 0.04 + 1.2 * sd * offset,
                    }
                    for seed, offset in enumerate(offsets)
                ],
                "summary": {
                    "delta_kl": {"mean": mean * 4 * eps, "std": sd * 4 * eps},
                    "kappa_ham": {"mean": mean + 0.04, "std": sd * 1.2},
                },
            }
            for eps, mean, sd in zip((0.001, 0.005, 0.01), means, deviations)
        ],
    }


class FigureCliTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.outputs = Path(temp_dir.name) / "reports"
        self.outputs.mkdir()
        self.figures = Path(temp_dir.name) / "figures"
        runs = {
            "wave10-diverse-ddp.json": [(0, 0.542248), (201_326_592, 0.6328), (332_136_448, 0.6410)],
            "wave10-cooldown-120m.json": [(0, 0.641), (60_424_192, 0.5815), (120_848_384, 0.532145)],
            "p1v3-ctrl-p0-33m.json": list(zip(range(0, 33_554_433, 8_388_608),
                                             (0.641, 0.6386, 0.6399, 0.6085, 0.578))),
            "p1v3-ctrl-p1-33m.json": list(zip(range(0, 33_554_433, 8_388_608),
                                             (0.641, 0.6564, 0.6632, 0.6328, 0.597))),
            SLOT2_REPORTS[0]: [(0, 11.86), (4_194_304, 3.71), (16_777_216, 2.0161)],
            SLOT2_REPORTS[1]: [(0, 12.50), (4_194_304, 3.87), (16_777_216, 2.0776)],
        }
        for name, points in runs.items():
            self.write_report(name, {**rung_report(points),
                                     "byte_census": {"total_bytes": 242_357_152}})
        curvature_models = (
            ("m1b-w10-cool120.json", 0.532145, (1.195, 1.468, 1.608), (0.135, 0.005, 0.042)),
            ("m1b-w9-cool120.json", 0.542248, (1.174, 1.409, 1.544), (0.097, 0.12, 0.053)),
            ("m1b-w8b-r9.json", 0.588770, (1.479, 1.479, 1.700), (0.144, 0.036, 0.028)),
            ("m1b-bonsai.json", 0.503303, (1.823, 1.895, 2.157), (0.196, 0.099, 0.036)),
        )
        for name, base, means, deviations in curvature_models:
            report = curvature_report(base, means, deviations)
            report["kl_base"].update({domain: base for domain in DOMAINS})
            self.write_report(name, report)
        self.write_report("wave10-cooldown-120m-latest.ppl.json", {"wt2_ppl": 21.295})
        self.write_report("ppl_bonsai17.json", {"wt2_ppl": 21.848})
        self.write_ci("v3_manifests/paired_ci_w10_w9_bonsai.json", "w10_cool120:w9_cool120",
                      -0.01010, [-0.01399, -0.00612], 47)
        self.write_ci("p1v3-ctrl-33m-paired-ci.json", "p0:p1", -0.01904, [-0.02268, -0.01563], 55)
        layers = {}
        for index, (_, layer, path) in enumerate(plot.PROJECTIONS):
            layers.setdefault(layer, {})[path] = {
                "dead_ns5_energy_frac_p0": 0.02,
                "dead_ns5_energy_frac_sat02": (index + 2) * 0.02,
                "bucket_alignment": {
                    arm: {bucket: {
                        "count": 128, "grad_cos": cosine, "sign_agree": agreement,
                        "weighted_cos": cosine / 3, "weighted_ste_cos": cosine / 2,
                    }
                          for bucket, (cosine, agreement) in zip(("dead", "q1", "q4"), bucket_values)}
                    for arm, bucket_values in (
                        ("p0", ((0.25, (index + 8) / 16), ((index + 2) / 8, 0.7), (0.5, 0.75 + 0.05 * index))),
                        ("p1", ((-(index + 4) / 8, 0.25), (-(index + 1) / 8, 0.4), (0.6, 0.8))),
                        ("sat02", ((-(index + 5) / 8, 0.2), (-0.1, 0.45), (0.5, 0.75))),
                    )
                },
            }
        self.write_report(GHOST_REPORT, {"ns5_ghost": {"projections": layers}})
        self.write_report("p1v3-ctrl-33m-quartile-audit.json", {
            "quartile_audit": {"settings": {"quartile_layers": [14]}, "arms": {
                arm: {"body_flip_frac": fraction, "layers": {
                    "14": {"projections": {"self_attn.q_proj": {"q4_over_q1_flip_ratio": ratio}}},
                    "27": {"body_flip_frac": 0.01},
                }} for arm, fraction, ratio in (("p0", 0.0252, 2), ("p1", 0.0248, 3))
            }},
        })

    def write_report(self, name, report):
        path = self.outputs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")

    def write_ci(self, name, pair, estimate, ci, wins):
        self.write_report(name, {
            "window_counts": dict.fromkeys(DOMAINS, 32),
            "bootstrap_row_clustered": {"windows_per_row": dict.fromkeys(DOMAINS, 2)},
            "comparisons_row_clustered": {pair: {"macro": {"sink_kl": {
                "estimate": estimate, "ci95": ci, "rows_won": wins, "n_rows": 64, "p_sign_flip": 0.0001,
            }}}},
        })

    def run_cli(self, *flags):
        return subprocess.run(
            [sys.executable, str(PLOT_SCRIPT), "--inputs-dir", str(self.outputs),
             "--out-dir", str(self.figures), *flags],
            capture_output=True, text=True, timeout=10,
        )

    def test_renders_three_compact_180_dpi_pngs_with_ghost_override(self):
        ghost_path = self.outputs / "custom-ghost.json"
        (self.outputs / GHOST_REPORT).rename(ghost_path)
        result = self.run_cli("--dpi", "180", "--ghost-json", str(ghost_path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(sorted(path.name for path in self.figures.iterdir()),
                         [f"figure-{i}.png" for i in range(1, 4)])
        for path in self.figures.iterdir():
            with Image.open(path) as png:
                self.assertEqual(png.format, "PNG")
                self.assertAlmostEqual(png.info["dpi"][0], 180, places=1)
                self.assertLess(path.stat().st_size, 200_000)

    def test_panel_bars_and_annotations_follow_receipts(self):
        fig = plot.figure_two(self.outputs)
        self.addCleanup(plot.plt.close, fig)
        left, right = fig.axes
        self.assertEqual([[bar.get_height() for bar in series] for series in left.containers], [
            [0.125, 0.1875, 0.25, 0.3125],
            [-0.0625, -0.125, -0.1875, -0.25],
            [-0.25, -0.3125, -0.375, -0.4375],
            [-0.3125, -0.375, -0.4375, -0.5],
        ])
        self.assertEqual([t.get_text() for t in left.get_xticklabels()],
                         ["L14.q_proj", "L14.mlp.down_proj", "L27.q_proj", "L27.mlp.down_proj"])
        self.assertEqual(left.get_ylabel(),
                         r"Scale-weighted STE alignment $\cos(a \odot G_{\mathrm{eff}}, \mathrm{NS5}(\cdot))$")
        self.assertEqual(left.texts[0].get_text(), "Fixed-scale STE ascent (< 0)")
        self.assertEqual(list(right.lines[0].get_ydata())[-1], 0.578)
        text = "\n".join(t.get_text() for t in fig.texts)
        self.assertIn("negative Q1 scale-weighted STE alignment on 4/4 projections", text)
        self.assertIn("5.00x", text)
        self.assertIn("50.0%–90.0%", text)
        self.assertIn("[-0.02268, -0.01563], 55/64 rows", text)
        self.assertIn("2.52% vs. 2.48%", text)
        self.assertIn("1.50×–1.50× on 1/1", text)

    def test_updating_ghost_receipt_changes_bars_and_note(self):
        report = plot.read_report(self.outputs / GHOST_REPORT)
        projection = report["ns5_ghost"]["projections"]["14"]["self_attn.q_proj"]
        alignment = projection["bucket_alignment"]
        alignment["p1"]["q1"]["grad_cos"] = 0.75
        alignment["p1"]["q1"]["weighted_ste_cos"] = 0.375
        alignment["p0"]["dead"]["sign_agree"] = 0.4
        alignment["p0"]["q4"]["sign_agree"] = 0.95
        projection["dead_ns5_energy_frac_sat02"] = 0.2
        self.write_report(GHOST_REPORT, report)

        fig = plot.figure_two(self.outputs)
        self.addCleanup(plot.plt.close, fig)
        self.assertEqual(fig.axes[0].containers[1][0].get_height(), 0.375)
        text = "\n".join(t.get_text() for t in fig.texts)
        self.assertIn("negative Q1 scale-weighted STE alignment on 3/4 projections", text)
        self.assertIn("10.00x", text)
        self.assertIn("40.0%–95.0%", text)

    def test_alignment_metric_labels_match_the_selected_quantity(self):
        for metric, ylabel, annotation in (
            ("weighted_cos", r"Scale-metric STE cosine", "Fixed-scale STE ascent (< 0)"),
            ("grad_cos", r"Unweighted direction cosine $\cos(G_{\mathrm{eff}}, \mathrm{NS5}(\cdot))$",
             "Unweighted direction reversal (< 0)"),
        ):
            with self.subTest(metric=metric):
                fig = plot.figure_two(self.outputs, alignment_metric=metric)
                self.addCleanup(plot.plt.close, fig)
                self.assertEqual(fig.axes[0].get_ylabel(), ylabel)
                self.assertEqual(fig.axes[0].texts[0].get_text(), annotation)

    def test_missing_bucket_alignment_in_primary_receipt_raises_value_error(self):
        report = plot.read_report(self.outputs / GHOST_REPORT)
        self.write_report(LEGACY_GHOST_REPORT, report)
        del report["ns5_ghost"]["projections"]["27"]["mlp.down_proj"]["bucket_alignment"]
        self.write_report(GHOST_REPORT, report)
        with self.assertRaisesRegex(ValueError, r"missing bucket_alignment for L27\.mlp\.down_proj"):
            plot.figure_two(self.outputs)

    def test_legacy_ghost_receipt_requires_bucket_alignment(self):
        legacy = self.outputs / LEGACY_GHOST_REPORT
        (self.outputs / GHOST_REPORT).rename(legacy)
        report = plot.read_report(legacy)
        for projection in report["ns5_ghost"]["projections"].values():
            for entry in projection.values():
                for variant in entry["bucket_alignment"].values():
                    for bucket in variant.values():
                        bucket.pop("weighted_cos", None)
                        bucket.pop("weighted_ste_cos", None)
        self.write_report(LEGACY_GHOST_REPORT, report)
        fig = plot.figure_two(self.outputs)
        self.addCleanup(plot.plt.close, fig)
        self.assertEqual(fig.axes[0].containers[1][0].get_height(), -0.125)
        self.assertEqual(fig.axes[0].get_ylabel(),
                         r"Unweighted direction cosine $\cos(G_{\mathrm{eff}}, \mathrm{NS5}(\cdot))$")
        self.assertEqual(fig.axes[0].texts[0].get_text(), "Unweighted direction reversal (< 0)")

        report = plot.read_report(legacy)
        del report["ns5_ghost"]["projections"]["14"]["self_attn.q_proj"]["bucket_alignment"]
        self.write_report(LEGACY_GHOST_REPORT, report)
        with self.assertRaisesRegex(ValueError, r"missing bucket_alignment for L14\.q_proj"):
            plot.figure_two(self.outputs)

    def test_missing_slot2_requires_explicit_placeholder(self):
        (self.outputs / SLOT2_REPORTS[1]).unlink()
        with self.assertRaises(FileNotFoundError):
            plot.figure_three(self.outputs)
        plot.plt.close("all")
        fig = plot.figure_three(self.outputs, allow_missing_slot2=True)
        self.addCleanup(plot.plt.close, fig)
        self.assertFalse(fig.axes[1].axison)
        self.assertIn(r"A  Baldassi Hamming curvature ($\bar{\kappa}$ vs. realized $\kappa$)",
                      [t.get_text() for t in fig.texts])

    def test_curvature_uses_mask_seed_statistics(self):
        _, points = plot.read_curvature(self.outputs / "m1b-w9-cool120.json")
        point = points[-1]
        self.assertEqual(point.eps, 0.01)
        self.assertEqual(len(point.expected_samples), 3)
        self.assertEqual(len(point.realized_samples), 3)
        self.assertAlmostEqual(point.expected, 1.544)
        self.assertAlmostEqual(point.realized, 1.584)
        self.assertAlmostEqual(point.expected_sd, 0.053 * math.sqrt(1.5))
        self.assertAlmostEqual(point.realized_sd, 0.053 * 1.2 * math.sqrt(1.5))

    def test_curvature_falls_back_to_summary_with_fewer_than_two_seeds(self):
        name = "m1b-w9-cool120.json"
        path = self.outputs / name
        report = json.loads(path.read_text(encoding="utf-8"))
        del report["uniform"][0]["per_seed"]
        report["uniform"][1]["per_seed"] = report["uniform"][1]["per_seed"][:1]
        self.write_report(name, report)

        _, points = plot.read_curvature(path)
        for point, mean, sd in zip(points[:2], (1.174, 1.409), (0.097, 0.12)):
            with self.subTest(eps=point.eps):
                self.assertEqual(point.expected_samples, ())
                self.assertEqual(point.realized_samples, ())
                self.assertAlmostEqual(point.expected, mean)
                self.assertAlmostEqual(point.realized, mean + 0.04)
                self.assertAlmostEqual(point.expected_sd, sd)
                self.assertAlmostEqual(point.realized_sd, sd * 1.2)

    def test_welch_test_at_one_percent(self):
        _, cooled = plot.read_curvature(self.outputs / "m1b-w9-cool120.json")
        _, bonsai = plot.read_curvature(self.outputs / "m1b-bonsai.json")
        statistic, p_value = plot.welch_test(bonsai[-1], cooled[-1])
        self.assertAlmostEqual(statistic, 13.5306572099)
        if plot.student_t is not None:
            self.assertAlmostEqual(p_value, 0.0003671398344, places=12)
        with patch.object(plot, "student_t", None):
            self.assertEqual(plot.welch_test(bonsai[-1], cooled[-1]), (statistic, None))


if __name__ == "__main__":
    unittest.main()
