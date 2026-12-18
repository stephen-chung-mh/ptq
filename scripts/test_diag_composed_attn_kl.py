from __future__ import annotations

from importlib.util import find_spec
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import diag_composed_attn_kl as diag
else:
    import diag_composed_attn_kl as diag


BATCH, LENGTH, WIDTH = 2, 24, 16
Q_HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
EPSILONS = (0.0, 1e-6)
ROPE_THETA = 1_000_000.0
DIVERGENCES = ("mean_kl", "mean_jsd", "mean_tv")


def _hadamard(width):
    matrix = torch.ones(1, 1)
    butterfly = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(width.bit_length() - 1):
        matrix = torch.kron(matrix, butterfly)
    return matrix * width**-0.5


def _scale_heads(weight, scales):
    return (weight.reshape(-1, HEAD_DIM, WIDTH) * scales[:, None, None]).reshape_as(weight)


def _tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=64, hidden_size=WIDTH, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=Q_HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
        rope_theta=ROPE_THETA,
    )
    if hasattr(config, "rope_parameters"):
        config.rope_parameters = {"rope_type": "default", "rope_theta": ROPE_THETA}
    return Qwen3ForCausalLM(config).eval()


class ComposedAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(13)
        self.h = torch.randn(BATCH, LENGTH, WIDTH, generator=rng)
        cos, sin = diag.qwen3_rope(torch.arange(LENGTH)[None, :], head_dim=HEAD_DIM, rope_theta=ROPE_THETA)
        self.teacher = dict(
            gamma_in=0.5 + torch.rand(WIDTH, generator=rng),
            W_q=torch.randn(Q_HEADS * HEAD_DIM, WIDTH, generator=rng),
            W_k=torch.randn(KV_HEADS * HEAD_DIM, WIDTH, generator=rng),
            gamma_q=0.5 + torch.rand(HEAD_DIM, generator=rng),
            gamma_k=0.5 + torch.rand(HEAD_DIM, generator=rng),
            num_q_heads=Q_HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM, rope_cos=cos, rope_sin=sin,
        )
        self.student = dict(self.teacher)
        for name in ("W_q", "W_k", "gamma_in", "gamma_q", "gamma_k"):
            param = self.teacher[name]
            self.student[name] = param + 0.15 * torch.randn(param.shape, generator=rng)

    def assert_symmetry(self, transform):
        for eps in EPSILONS:
            with self.subTest(rms_norm_eps=eps):
                teacher, student = (dict(params, rms_norm_eps=eps) for params in (self.teacher, self.student))
                reference = diag.composed_attention_probs(self.h, **teacher)
                noisy = diag.composed_attention_probs(self.h, **student)
                h_exact, exact = transform(self.h, teacher)
                h_noisy, transformed = transform(self.h, student)
                exact_probs = diag.composed_attention_probs(h_exact, **exact)
                transformed_probs = diag.composed_attention_probs(h_noisy, **transformed)

                exact_metrics = diag.attention_prob_divergence(*reference, *exact_probs)
                before = diag.attention_prob_divergence(*reference, *noisy)
                after = diag.attention_prob_divergence(*reference, *transformed_probs)
                self.assertLess(exact_metrics["mean_kl"], 1e-6)
                self.assertGreater(before["mean_kl"], 1e-3)
                for metric in DIVERGENCES:
                    with self.subTest(metric=metric):
                        self.assertLess(exact_metrics[metric], 1e-5)
                        self.assertLess(abs(before[metric] - after[metric]), 1e-5)

    def test_g2_per_head_scaling(self):
        q_scales = torch.tensor([0.2, 0.7, 2.0, 10.0])
        k_scales = torch.tensor([0.3, 4.5])

        def transform(h, params):
            return h, dict(params, W_q=_scale_heads(params["W_q"], q_scales),
                           W_k=_scale_heads(params["W_k"], k_scales))

        # The epsilon term breaks exact homogeneity. Check numerical agreement at 1e-6.
        self.assert_symmetry(transform)

    def test_g3_global_residual_scaling(self):
        self.assert_symmetry(lambda h, params: (7.3 * h, params))

    def test_g5a_pre_norm_absorption(self):
        scale = torch.exp(torch.linspace(math.log(0.2), math.log(5.0), WIDTH))

        def transform(h, params):
            return h, dict(params, gamma_in=params["gamma_in"] * scale,
                           W_q=params["W_q"] / scale, W_k=params["W_k"] / scale)

        self.assert_symmetry(transform)

    def test_g5b_rope_paired_reciprocal_scaling(self):
        scale = torch.tensor([0.25, 0.8, 1.6, 4.0]).repeat(2)

        def transform(h, params):
            return h, dict(params, gamma_q=params["gamma_q"] * scale, gamma_k=params["gamma_k"] / scale)

        self.assert_symmetry(transform)

    def test_joint_rope_paired_sign_flips(self):
        rng = torch.Generator().manual_seed(23)
        pairs = torch.randint(0, 2, (KV_HEADS, HEAD_DIM // 2), generator=rng) * 2 - 1
        k_signs = pairs.repeat(1, 2)
        q_signs = k_signs.repeat_interleave(Q_HEADS // KV_HEADS, dim=0)

        def transform(h, params):
            return h, dict(params, W_q=params["W_q"] * q_signs.reshape(-1, 1),
                           W_k=params["W_k"] * k_signs.reshape(-1, 1))

        self.assert_symmetry(transform)

    def test_quarot_r1(self):
        rotation = _hadamard(WIDTH)
        self.teacher["gamma_in"] = self.student["gamma_in"] = torch.ones(WIDTH)

        def transform(h, params):
            return h @ rotation, dict(params, W_q=params["W_q"] @ rotation, W_k=params["W_k"] @ rotation)

        self.assert_symmetry(transform)

    def test_rotated_rtn_folds_the_input_gain_before_quantizing(self):
        rotation = _hadamard(WIDTH)
        # Bypass rounding so this compares the exact QuaRot-R1 inputs to RTN.
        with patch.object(diag.gauge, "q10_rtn", side_effect=lambda weight, *, lab: weight):
            weights = diag._rtn_weights(self.teacher, lab=None, fwht=lambda weight: weight @ rotation)
        torch.testing.assert_close(weights["gamma_in"], torch.ones(WIDTH))
        for eps in EPSILONS:
            with self.subTest(rms_norm_eps=eps):
                teacher = diag.composed_attention_probs(self.h, **self.teacher, rms_norm_eps=eps)
                rotated = diag.composed_attention_probs(self.h @ rotation, **weights, rms_norm_eps=eps)
                self.assertLess(diag.attention_prob_divergence(*teacher, *rotated)["mean_kl"], 1e-6)

    def test_causal_probabilities_and_masked_log_probabilities(self):
        p, log_p = diag.composed_attention_probs(self.h, **self.teacher, rms_norm_eps=1e-6)
        self.assertEqual(p.shape, (BATCH, Q_HEADS, LENGTH, LENGTH))
        self.assertEqual(p.dtype, torch.float32)
        self.assertEqual(log_p.dtype, torch.float32)
        future = torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu_(1)
        self.assertTrue((p[..., future] == 0).all())
        self.assertTrue(torch.isneginf(log_p[..., future]).all())
        self.assertTrue((p[..., 0, 0] == 1).all())
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        result = diag.attention_prob_divergence(p, log_p, p, log_p)
        for metric in DIVERGENCES:
            self.assertLess(result[metric], 1e-6)
        self.assertEqual(result["top1_agree"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_divergence_aggregation_includes_key_zero_and_skips_first_query(self):
        p_teacher = torch.tensor([[[[1.0, 0.0], [0.75, 0.25]]]]).expand(2, 2, -1, -1)
        p_student = p_teacher.clone()
        p_student[:, 0, 1] = torch.tensor([0.25, 0.75])
        p_student[1, 1, 1] = torch.tensor([0.5, 0.5])
        result = diag.attention_prob_divergence(p_teacher, p_teacher.log(), p_student, p_student.log())
        swapped_kl = 0.5 * math.log(3.0)
        uniform_kl = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        uniform_jsd = 0.5 * (
            0.75 * math.log(1.2) + 0.25 * math.log(2 / 3)
            + 0.5 * math.log(0.8) + 0.5 * math.log(4 / 3)
        )
        expected_kl = (2 * swapped_kl + uniform_kl) / 4
        self.assertAlmostEqual(result["mean_kl"], expected_kl, places=6)
        self.assertAlmostEqual(result["mean_jsd"], (2 * uniform_kl + uniform_jsd) / 4, places=6)
        self.assertAlmostEqual(result["mean_tv"], (2 * 0.5 + 0.25) / 4, places=6)
        self.assertEqual(result["top1_agree"], 0.5)
        self.assertAlmostEqual(result["head_kl_median"], expected_kl, places=6)
        self.assertAlmostEqual(result["head_kl_max"], swapped_kl, places=6)
        torch.testing.assert_close(torch.tensor(result["per_seq_kl"]),
                                   torch.tensor([swapped_kl / 2, (swapped_kl + uniform_kl) / 2]))
        torch.testing.assert_close(torch.tensor(result["by_head_kl"]),
                                   torch.tensor([swapped_kl, uniform_kl / 2]))

    @unittest.skipUnless(find_spec("transformers"), "Transformers is unavailable")
    def test_qwen3_rope_parity(self):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        model = _tiny_qwen3()
        positions = torch.arange(LENGTH)[None, :] + torch.tensor([[0], [791]])
        expected_cos, expected_sin = model.model.rotary_emb(self.h, positions)
        cos, sin = diag.qwen3_rope(positions, head_dim=HEAD_DIM, rope_theta=ROPE_THETA)
        for actual, expected in ((cos, expected_cos), (sin, expected_sin)):
            self.assertLess((actual - expected).abs().max().item(), 1e-6)

        q = self.h.repeat(1, 1, 2).reshape(BATCH, LENGTH, Q_HEADS, HEAD_DIM).transpose(1, 2)
        k = self.h.reshape(BATCH, LENGTH, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, expected_cos, expected_sin)
        for raw, expected in ((q, q_rot), (k, k_rot)):
            actual = diag._apply_rope(raw, cos.unsqueeze(1), sin.unsqueeze(1))
            self.assertLess((actual - expected).abs().max().item(), 1e-6)

    @unittest.skipUnless(find_spec("transformers"), "Transformers is unavailable")
    @torch.no_grad()
    def test_capture_pre_norm_residuals_in_window_order(self):
        model = _tiny_qwen3().bfloat16()
        model.model.layers[0].input_layernorm.weight.fill_(2.0)
        rows = torch.arange(BATCH * LENGTH).reshape(BATCH, LENGTH)
        windows = {"c4_val": rows, "gsm8k_val": rows.flip((0, 1))}
        captured = diag.capture_teacher_residuals(model, windows, (0,), device="cpu", batch_size=1)
        for domain, ids in windows.items():
            with self.subTest(domain=domain):
                expected = model.model.embed_tokens(ids).float()
                torch.testing.assert_close(captured[domain][0], expected, rtol=0, atol=0)

    def test_cli_self_test(self):
        result = subprocess.run(
            [sys.executable, str(Path(diag.__file__).resolve()), "--self-test"],
            capture_output=True, text=True, check=True, timeout=60,
        )
        summary, status = result.stdout.splitlines()
        metrics = json.loads(summary)
        self.assertLess(metrics["mean_kl"], 1e-6)
        self.assertIn("self-test passed", status)


if __name__ == "__main__":
    unittest.main()
