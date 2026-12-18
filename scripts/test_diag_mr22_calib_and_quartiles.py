"""Synthetic tests for temperature fitting, query masks, and quartile mobility."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

if __package__:
    from . import diag_mr22_calib_and_quartiles as diag
else:
    import diag_mr22_calib_and_quartiles as diag


class TemperatureTests(unittest.TestCase):
    def test_exact_temperature_recovery_across_chunks(self):
        rng = torch.Generator().manual_seed(22)
        teacher = 2 * torch.randn(2, 140, 8, generator=rng)
        student = teacher / 1.25
        head = torch.eye(teacher.size(-1))
        roles = torch.arange(2 * 139).reshape(2, 139) % len(diag.TOKEN_ROLES)
        stats = diag.project_and_score([teacher], head, {"student": ([student], head)}, roles)["student"]

        self.assertEqual(len(diag.ALPHAS), 38)
        self.assertEqual(stats["best_alpha_overall"], 1.25)
        self.assertEqual(stats["tfit_overall"], 0.80)
        self.assertLess(stats["tfit_mean_kl"], 1e-6)
        self.assertEqual(stats["overall_top1_agree"], 1.0)
        self.assertEqual(stats["overall_top5_agree"], 1.0)
        expected_logits = teacher[:, 1:].flatten(0, 1)
        scaled_logits = student[:, 1:].flatten(0, 1)
        p_teacher = expected_logits.softmax(-1)
        for index in (0, diag.RAW_ALPHA_INDEX, len(diag.ALPHAS) - 1):
            log_p_student = (diag.ALPHAS[index] * scaled_logits).log_softmax(-1)
            kl = F.kl_div(log_p_student, p_teacher, reduction="none").sum(-1)
            self.assertAlmostEqual(stats["mean_kl_by_alpha"][index], float(kl.mean()), places=6)
            for role_index, role in enumerate(diag.TOKEN_ROLES):
                expected = kl[roles.flatten() == role_index]
                row = stats["by_token_role"][role]
                self.assertEqual(row["token_count"], len(expected))
                self.assertAlmostEqual(row["mean_kl_by_alpha"][index], float(expected.mean()), places=6)
        self.assertEqual(sum(row["token_count"] for row in stats["by_teacher_entropy"].values()), 278)

    def test_low_entropy_comparisons_use_domain_temperatures(self):
        def report(raw, fitted, top1):
            return {"by_teacher_entropy": {"H_lt_0.25": {
                "token_count": 20, "raw_mean_kl": raw, "at_domain_tfit_mean_kl": fitted, "top1_agree": top1,
            }}}

        bonsai = report(0.20, 0.15, 0.95)
        for fitted, verdict in ((0.25, "CALIBRATION_DOMINANT"), (0.30, "MIXED"),
                                (0.35, "EXECUTION_OR_DATA_DOMINANT")):
            with self.subTest(fitted=fitted):
                result = diag.low_entropy_comparison(report(0.40, fitted, 0.85), bonsai)
                self.assertAlmostEqual(result["h_lt_025_excess_raw"], 0.20)
                self.assertAlmostEqual(result["h_lt_025_excess_at_student_tfit"], fitted - 0.20)
                self.assertAlmostEqual(result["h_lt_025_excess_both_tfit"], fitted - 0.15)
                self.assertAlmostEqual(result["frac_excess_removed_by_student_tfit"], (0.40 - fitted) / 0.20)
                self.assertAlmostEqual(result["frac_excess_removed_both_tfit"], (0.35 - fitted) / 0.20)
                self.assertAlmostEqual(result["h_lt_025_top1_gap"], -0.10)
                self.assertEqual(result["verdict"], verdict)


class AttentionTests(unittest.TestCase):
    def test_query_subsets_and_bonsai_head_counts(self):
        class Tokenizer:
            def batch_decode(self, rows, **kwargs):
                decoded = ("start", "prefix", "=", "7", " stone", "-", "cat", " and", "answer", "8")
                return [decoded[token] for (token,) in rows]

        roles = diag.closedloop.decode_roles(Tokenizer(), torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9]]))
        bonsai = torch.zeros(2, 16, 5, len(diag.attn.METRIC_NAMES))
        indices = torch.arange(160).reshape(2, 16, 5)
        bonsai[..., 0] = 1 + indices / 128
        bonsai[..., 3] = indices % 3 == 0
        student = bonsai.clone()
        student[..., 0] += 0.25
        for query in (0, 1, 3):
            student[0, :5, query, 0] -= 0.50
        student[:, 5:7, :, 0] -= 0.50
        student[:, 7] = bonsai[:, 7]
        student_stats = diag.summarize_query_attention(student, roles)
        bonsai_stats = diag.summarize_query_attention(bonsai, roles)
        diag.attention_vs_bonsai(student_stats, bonsai_stats)

        positions = {
            "all_queries": [(row, query) for row in range(2) for query in range(5)],
            "arith_queries": [(0, 0), (0, 1), (0, 3)],
            "prose_queries": [(0, 2), (0, 4), (1, 0), (1, 1), (1, 4)],
        }
        for subset, queries in positions.items():
            with self.subTest(subset=subset):
                rows = torch.stack([student[row, :, query] for row, query in queries]).double()
                head_kl = rows[..., 0].mean(dim=0)
                result = student_stats[subset]
                self.assertEqual(result["query_count"], len(queries))
                self.assertEqual(result["by_head_kl"], head_kl.tolist())
                self.assertAlmostEqual(result["mean_kl"], float(rows[..., 0].mean()))
                self.assertAlmostEqual(result["top1_agree"], float(rows[..., 3].mean()))
                self.assertEqual(result["by_head_top1_agree"], rows[..., 3].mean(dim=0).tolist())
                self.assertAlmostEqual(result["worst3_heads_mean_kl"], float(head_kl.topk(3).values.mean()))
        self.assertEqual(student_stats["all_queries"]["heads_beating_bonsai"], 2)
        self.assertEqual(student_stats["arith_queries"]["heads_beating_bonsai"], 7)
        for subset in ("all_queries", "arith_queries"):
            base_kl = torch.stack([bonsai[row, :, query, 0] for row, query in positions[subset]]).double().mean(0)
            expected_delta = student_stats[subset]["worst3_heads_mean_kl"] - float(base_kl.topk(3).values.mean())
            self.assertAlmostEqual(student_stats[subset]["worst3_delta_vs_bonsai"], expected_delta)


class QuartileAuditTests(unittest.TestCase):
    def test_parent_quartiles_and_head_anova(self):
        parent, arm = {}, {}
        for layer, group_size in ((0, 4), (1, 8)):
            for name in diag.BODY_PROJECTIONS:
                key = f"model.layers.{layer}.{name}"
                scales = torch.tensor([1., 2., 4., 8.]).repeat(32, 1)
                latents = torch.ones(32, 4, group_size)
                latents[:, :, 0] = 0
                changed_latents = latents.clone()
                change = torch.zeros_like(scales)
                if layer == 0:
                    heads = diag.HEAD_COUNTS.get(name, 16)
                    head_shift = (torch.arange(heads) % 2).repeat_interleave(32 // heads)
                    change = math.log(2) * (torch.tensor([-1., 0., 1., 2.]) + 2 * head_shift[:, None])
                    for quartile, count in enumerate((1, 0, 2, 4)):
                        changed_latents[:, quartile, :count] = -1
                parent[f"{key}.s0"] = arm[f"{key}.s0"] = scales
                parent[f"{key}.phi"], arm[f"{key}.phi"] = torch.zeros_like(scales), change
                parent[f"{key}.w_lat"] = latents
                arm[f"{key}.w_lat"] = changed_latents

        flat_parent = {key: value.flatten(1) if key.endswith(".w_lat") else value for key, value in parent.items()}
        flat_arm = {key: value.flatten(1) if key.endswith(".w_lat") else value for key, value in arm.items()}
        report = diag.audit_arm(flat_parent, flat_arm, (0,))
        for name, stats in report["layers"]["0"]["projections"].items():
            with self.subTest(projection=name):
                self.assertEqual(stats["q1_to_q4_flip_fracs"], [0.25, 0.0, 0.5, 1.0])
                self.assertEqual(stats["q4_over_q1_flip_ratio"], 4.0)
                self.assertEqual(stats["total_flip_frac"], 7 / 16)
                self.assertEqual(stats["parent_p95_p05"], 8.0)
                self.assertAlmostEqual(stats["arm_p95_p05"], 256.0, places=4)
                for measured, multiplier in zip(stats["q1_to_q4_dlog_scale"], range(4), strict=True):
                    self.assertAlmostEqual(measured, multiplier * math.log(2), places=6)
                if name in diag.HEAD_COUNTS:
                    self.assertAlmostEqual(stats["parent_r2_head"], 0.0)
                    self.assertAlmostEqual(stats["r2_head"], 1 / 6, places=6)
                    self.assertAlmostEqual(stats["c_h_max_min_ratio"], 4.0, places=6)
                self.assertAlmostEqual(report["all_layers_by_projection"][name]["total_flip_frac"], 7 / 48)
        self.assertEqual(report["layers"]["0"]["body_flip_frac"], 7 / 16)
        self.assertEqual(report["layers"]["1"], {"body_flip_frac": 0.0})
        self.assertAlmostEqual(report["body_flip_frac"], 7 / 48)
        with TemporaryDirectory() as directory:
            parent_path = Path(directory) / "parent.pt"
            arm_path = Path(directory) / "arm.pt"
            torch.save(parent, parent_path)
            grouped_parent = diag.load_state_dict(parent_path)
            for wrapper in ("state_dict", "model_state_dict", "model"):
                with self.subTest(wrapper=wrapper):
                    torch.save({wrapper: arm}, arm_path)
                    grouped_arm = diag.load_state_dict(arm_path)
                    self.assertEqual(diag.audit_arm(grouped_parent, grouped_arm, (0,)), report)


if __name__ == "__main__":
    unittest.main()
