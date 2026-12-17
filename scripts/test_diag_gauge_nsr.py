from __future__ import annotations

import math
import unittest

import torch

import diag_gauge_nsr as diag


def _fwht(x):
    width = x.shape[-1]
    value = x.float()
    for stage in range(width.bit_length() - 1):
        stride = 1 << stage
        blocks = value.unflatten(-1, (width // (2 * stride), 2, stride))
        even, odd = blocks.unbind(-2)
        value = torch.stack((even + odd, even - odd), dim=-2).flatten(-3)
    return value * width ** -0.5


def _scale_heads(weight, scales, head_dim):
    return (weight.view(len(scales), head_dim, -1) * scales[:, None, None]).reshape_as(weight)


class GaugeMetricTests(unittest.TestCase):
    def test_g2_metrics_are_head_gauge_invariant(self):
        torch.manual_seed(4)
        heads, head_dim, width, tokens = 4, 8, 16, 96
        teacher = torch.randn(heads * head_dim, width)
        error = torch.randn_like(teacher) * 0.04
        student = teacher + error
        x = torch.randn(tokens, width)
        gamma = torch.rand(head_dim).add_(0.5)
        scales = torch.tensor([0.2, 0.7, 2.0, 10.0])
        before = diag.qk_metrics(student, teacher, x, head_dim=head_dim,
                                 gamma_teacher=gamma, gamma_student=gamma, eps=0.0)
        after = diag.qk_metrics(_scale_heads(student, scales, head_dim), teacher, x,
                                head_dim=head_dim, gamma_teacher=gamma,
                                gamma_student=gamma, eps=0.0)
        self.assertGreater(abs(before["global_nsr_act"] - after["global_nsr_act"]), 1e-3)
        for key in ("nsr_act_per_head", "rel_err_per_head", "post_norm_unit_cos",
                    "post_norm_unit_rel_l2", "post_norm_cos", "post_norm_rel_l2"):
            with self.subTest(metric=key):
                self.assertLess(abs(before[key] - after[key]), 1e-5)

    def test_zero_error_g2_global_alpha_trap(self):
        torch.manual_seed(5)
        heads, head_dim, width = 4, 8, 16
        direction = torch.randn(width)
        teacher = torch.randn(heads * head_dim, 1) @ direction[None, :]
        scales = torch.tensor([0.2, 0.6, 2.0, 10.0])
        student = _scale_heads(teacher, scales, head_dim)
        x = direction.repeat(128, 1)
        gamma = torch.ones(head_dim)
        metrics = diag.qk_metrics(student, teacher, x, head_dim=head_dim,
                                  gamma_teacher=gamma, gamma_student=gamma, eps=0.0)
        self.assertGreater(metrics["global_nsr_act"], 1.5)
        self.assertLess(metrics["rel_err_per_head"], 1e-6)
        self.assertGreater(metrics["post_norm_unit_cos"], 0.999999)

    def test_g4a_g3_and_quarot_branch_invariance(self):
        torch.manual_seed(6)
        tokens, width, ff = 64, 16, 32
        u = torch.randn(tokens, width)
        gate = torch.randn(ff, width)
        up = torch.randn(ff, width)
        down = torch.randn(width, ff)
        student_gate = gate + 0.03 * torch.randn_like(gate)
        student_up = up + 0.03 * torch.randn_like(up)
        student_down = down + 0.03 * torch.randn_like(down)
        lam = torch.exp(torch.linspace(math.log(0.2), math.log(5.0), ff))

        baseline = diag.mlp_branch_metrics(
            u, gate, up, down, u, student_gate, student_up, student_down,
        )
        candidates = {
            "G3": diag.mlp_branch_metrics(
                u, gate, up, down, u, student_gate, student_up, 3.7 * student_down,
            ),
            "G4a": diag.mlp_branch_metrics(
                u, gate, up, down, u, student_gate, lam[:, None] * student_up,
                student_down * lam[None, :].reciprocal(),
            ),
        }

        hadamard = _fwht(torch.eye(width))
        rotated = diag.mlp_branch_metrics(
            _fwht(u), gate @ hadamard, up @ hadamard, down,
            _fwht(u), student_gate @ hadamard, student_up @ hadamard,
            _fwht(student_down.T).T,
            quarot=True, fwht=_fwht,
        )
        candidates["QuaRot"] = rotated

        for label, result in candidates.items():
            with self.subTest(candidate=label, metric="cos"):
                self.assertLess(abs(baseline["mlp_branch_cos"] -
                                   result["mlp_branch_cos"]), 1e-5)
            with self.subTest(candidate=label, metric="scale_aligned_rel_l2"):
                self.assertLess(abs(baseline["mlp_branch_scale_aligned_rel_l2"] -
                                   result["mlp_branch_scale_aligned_rel_l2"]), 1e-5)

    def test_self_test_and_norm_extraction(self):
        summary = diag.self_test()
        self.assertTrue(all(math.isfinite(value) for value in summary.values()))

        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError:
            Qwen3Config = Qwen3ForCausalLM = None
        if Qwen3Config is not None:
            config = Qwen3Config(
                hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                vocab_size=64, tie_word_embeddings=True, use_cache=False,
            )
            tiny = Qwen3ForCausalLM(config)
            self.assertEqual(len(tiny.model.layers), 2)

        class LogGain:
            base_weight = torch.tensor([1.0, 2.0])
            log_gain = torch.tensor([0.2, -0.3])

        expected = torch.tensor([math.exp(0.2), 2.0 * math.exp(-0.3)])
        torch.testing.assert_close(diag.effective_norm_weight(LogGain()), expected)

        try:
            from diag_mr8_cus import subspace_metrics as reference_metrics
        except ImportError:
            self.skipTest("diag_mr8_cus is unavailable in this environment")
        torch.manual_seed(7)
        reference = torch.randn(12, 8)
        weight = reference + 0.1 * torch.randn_like(reference)
        x = torch.randn(32, 8)
        vh = torch.linalg.svd(x, full_matrices=False).Vh
        ours = diag.subspace_metrics(weight, reference, x, vh)
        expected_metrics = reference_metrics(weight, reference, x, vh)
        self.assertAlmostEqual(ours["nsr_act"], expected_metrics["nsr_act"], delta=1e-10)


if __name__ == "__main__":
    unittest.main()
