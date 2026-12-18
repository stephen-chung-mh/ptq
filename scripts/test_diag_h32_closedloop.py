"""Unit tests for closed-loop token KL, attention, and NS5 diagnostics."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import diag_h32_closedloop as diag
else:
    import diag_h32_closedloop as diag


class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)


class ClosedLoopAttentionTests(TorchTests):
    def setUp(self):
        rng = torch.Generator().manual_seed(12)
        self.s = torch.randn(2, 17, 16, generator=rng)
        self.t = self.s + 0.3 * torch.randn(self.s.shape, generator=rng)
        cos, sin = diag.attn.qwen3_rope(torch.arange(17)[None, :], head_dim=8, rope_theta=1e6)
        self.weights = dict(
            gamma_in=0.8 + torch.rand(16, generator=rng),
            W_q=torch.randn(32, 16, generator=rng),
            W_k=torch.randn(16, 16, generator=rng),
            gamma_q=0.8 + torch.rand(8, generator=rng),
            gamma_k=0.8 + torch.rand(8, generator=rng),
            num_q_heads=4, num_kv_heads=2, head_dim=8, rms_norm_eps=1e-6,
            rope_cos=cos, rope_sin=sin,
        )
        self.teacher = dict(self.weights, W_q=self.weights["W_q"] + 0.12)
        self.reference = self.composed(self.s, self.weights)
        self.metrics = diag.closed_loop_metrics(self.t, self.s, self.teacher, self.weights)

    @staticmethod
    def composed(states, weights):
        probabilities, _ = diag.attn.composed_attention_probs(states, **weights)
        return probabilities

    def check_invariance(self, states, **changes):
        weights = dict(self.weights, **changes)
        probabilities = self.composed(states, weights)
        self.assertLess((self.reference - probabilities).abs().max().item(), 1e-5)
        candidate = diag.closed_loop_metrics(self.t, states, self.teacher, weights)
        self.assertGreater(self.metrics[..., 0].mean().item(), 1e-3)
        self.assertLess((candidate - self.metrics).abs().max().item(), 1e-5)

    def test_g2_query_and_key_norm_scaling(self):
        q = self.weights["W_q"].reshape(4, 8, 16)
        k = self.weights["W_k"].reshape(2, 8, 16)
        q_factors = torch.tensor([0.7, 1.25, 2.0, 3.0])
        k_factors = torch.tensor([0.65, 2.3])
        self.check_invariance(
            self.s, W_q=(q * q_factors[:, None, None]).flatten(0, 1),
            W_k=(k * k_factors[:, None, None]).flatten(0, 1),
        )

    def test_g3_residual_scale(self):
        scales = torch.linspace(0.8, 4.0, self.s.shape[1])[None, :, None]
        self.check_invariance(self.s * scales)

    def test_g5a_absorb_input_norm(self):
        self.check_invariance(
            self.s, gamma_in=torch.ones(16),
            W_q=self.weights["W_q"] * self.weights["gamma_in"],
            W_k=self.weights["W_k"] * self.weights["gamma_in"],
        )

    def test_g5b_shared_norm_gain(self):
        gains = torch.tensor([0.3, 1.2, 2.3, 4.7]).repeat(2)
        self.check_invariance(
            self.s, gamma_q=self.weights["gamma_q"] * gains, gamma_k=self.weights["gamma_k"] / gains,
        )

    def test_rope_pair_sign_flips(self):
        k_signs = torch.tensor([[1, -1, -1, 1], [-1, 1, -1, -1]]).repeat(1, 2)
        q_signs = k_signs.repeat_interleave(2, dim=0)
        self.check_invariance(
            self.s, W_q=self.weights["W_q"] * q_signs.reshape(-1, 1),
            W_k=self.weights["W_k"] * k_signs.reshape(-1, 1),
        )

    def test_dense_orthogonal_residual_rotation(self):
        rng = torch.Generator().manual_seed(15)
        rotation, _ = torch.linalg.qr(torch.randn(16, 16, generator=rng))
        gain = self.weights["gamma_in"]
        self.check_invariance(
            self.s @ rotation, gamma_in=torch.ones_like(gain),
            W_q=(self.weights["W_q"] * gain) @ rotation,
            W_k=(self.weights["W_k"] * gain) @ rotation,
        )

    @torch.no_grad()
    def test_rotated_candidates_match_their_own_live_qwen_attention(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        lab, _, quarot = diag.gauge.load_lab_stack()
        config = Qwen3Config(
            vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, tie_word_embeddings=True,
        )
        config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            model = Qwen3ForCausalLM(config).eval()
        student = quarot.prepare_quarot_student(model, mode="hard_ste", freeze_vocab_signs=True)
        rtn = diag.quantize_rotated_rtn(model, lab)
        self.assertIs(rtn.lm_head.weight, rtn.model.embed_tokens.weight)
        for path in (*lab.body_paths(rtn), "model.embed_tokens"):
            weight = rtn.get_submodule(path).weight
            groups = weight.abs().unflatten(1, (-1, lab.GROUP_SIZE))
            self.assertTrue(torch.equal(groups, groups[..., :1].expand_as(groups)))
            self.assertTrue(torch.equal(groups, groups.half().float()))

        ids = torch.arange(34).reshape(2, 17)
        for label, candidate in (("rtn_rot", rtn), ("student", student)):
            with self.subTest(candidate=label), lab._evaluation_weights(candidate, hard=True):
                with diag.capture_residuals(candidate, (0, 1)) as states:
                    live = candidate.model(input_ids=ids, use_cache=False, output_attentions=True).attentions
                self.assertIsNotNone(live)
                torch.testing.assert_close(states[0], candidate.model.embed_tokens(ids))
                weights = diag.attention_weights(candidate, (0, 1), torch.device("cpu"))
                for layer, expected in enumerate(live):
                    weights[layer]["rope_cos"] = weights[layer]["rope_cos"][:, :ids.shape[1]]
                    weights[layer]["rope_sin"] = weights[layer]["rope_sin"][:, :ids.shape[1]]
                    actual = self.composed(states[layer], weights[layer])
                    self.assertLess((actual - expected).abs().max().item(), 1e-5)
                wrongly_rotated = self.composed(quarot.fwht(states[1]), weights[1])
                self.assertGreater((wrongly_rotated - live[1]).abs().max().item(), 1e-5)

    def test_deep_sanity_rejects_a_tie_and_reports_missing_layers(self):
        def candidate(kl):
            return dict(macro_mean={"mean_kl": kl}, by_domain={"c4_val": {"mean_kl": kl}})

        candidates = {"rtn_rot": candidate(2), "bonsai": candidate(1), "student": candidate(0.5)}
        layers = {str(layer): {"candidates": candidates.copy()} for layer in diag.DEEP_LAYERS}
        self.assertIs(diag.attention_sanity(layers, candidates)["passed"], True)
        del layers["14"]
        self.assertIsNone(diag.attention_sanity(layers, candidates)["passed"])
        layers["27"]["candidates"]["student"] = candidate(2)
        self.assertIs(diag.attention_sanity(layers, candidates)["passed"], False)


class TokenAttributionTests(TorchTests):
    def test_token_roles_and_four_token_lookback(self):
        cases = (
            ("42", ("a", "=", "b", "c", "d"), "result_digit"),
            ("4", ("=", "a", "b", "c", "d"), "other_digit"),
            ("3rd", ("prefix << suffix",), "result_digit"),
            ("9", ("####",), "result_digit"),
            ("1", (" $",), "result_digit"),
            ("$9.50", (), "result_digit"),
            (" $9.50", (), "other_digit"),
            (" A7 ", (), "other_digit"),
            (" 😊٧ ", ("=",), "other_prose"),
            (" [+=:] ", (), "math_operator"),
            (" . ", (), "other_prose"),
            ("3+", (), "other_digit"),
            (" +word ", (), "other_prose"),
            ("\n", (), "reasoning_syntax"),
            ("\n\n", (), "reasoning_syntax"),
            ("Therefore ", (), "reasoning_syntax"),
            ("then,", (), "other_prose"),
            ("", (), "other_prose"),
        )
        roles = []
        for token, context, expected in cases:
            with self.subTest(token=token, context=context):
                role = diag.classify_token_role(token, context)
                self.assertEqual(role, expected)
                self.assertEqual(diag.TOKEN_ROLES.count(role), 1)
                roles.append(role)
        self.assertEqual(set(roles), set(diag.TOKEN_ROLES))

    def test_partition_reconstructs_kl_and_signed_excess(self):
        roles = torch.tensor([[0, 1, 2], [3, 4, 4]])
        entropy = torch.tensor([[0.0, 0.25, 0.99], [1.0, 2.499, 2.5]])
        entropy_groups = diag.entropy_strata(entropy)
        torch.testing.assert_close(entropy_groups, torch.tensor([[0, 1, 1], [2, 2, 3]]))
        kl = {
            "bonsai": torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
            "student": torch.tensor([[1.0, 0.25, 2.0], [0.5, 0.75, 1.0]]),
            "rtn_rot": torch.full((2, 3), 12.5),
        }
        for groups, names in ((roles, diag.TOKEN_ROLES), (entropy_groups, diag.ENTROPY_STRATA)):
            attribution = diag.partition_attribution(groups, names, kl, ("student",))
            self.assertEqual(sum(row["token_count"] for row in attribution.values()), groups.numel())
            self.assertAlmostEqual(math.fsum(row["token_frac"] for row in attribution.values()), 1.0)
            for label, values in kl.items():
                entries = [row["candidates"][label] for row in attribution.values()]
                self.assertAlmostEqual(math.fsum(row["kl_contribution"] for row in entries),
                                       values.double().mean().item(), places=14)
            entries = [row["candidates"]["student"] for row in attribution.values()]
            total_excess = (kl["student"] - kl["bonsai"]).double().mean().item()
            self.assertAlmostEqual(math.fsum(row["excess_contribution"] for row in entries),
                                   total_excess, places=14)
            self.assertAlmostEqual(math.fsum(row["share_of_total_excess"] for row in entries), 1.0, places=14)
            for row in attribution.values():
                student = row["candidates"]["student"]
                self.assertAlmostEqual(student["excess_contribution"], row["token_frac"] * student["excess_kl"])
            self.assertNotIn("excess_kl", next(iter(attribution.values()))["candidates"]["rtn_rot"])

    def test_empty_strata_and_zero_total_excess(self):
        values = torch.tensor([0.5, 2.0])
        result = diag.partition_attribution(
            torch.zeros(2, dtype=torch.long), diag.TOKEN_ROLES,
            {"bonsai": values, "student": values.clone()}, ("student",),
        )
        empty = result["other_prose"]["candidates"]["student"]
        self.assertEqual(empty["kl_contribution"], 0.0)
        self.assertIsNone(empty["mean_kl"])
        for row in result.values():
            self.assertIsNone(row["candidates"]["student"]["share_of_total_excess"])
        json.dumps(result, allow_nan=False)

    def test_sink_mask_and_shift_match_lab_evaluate(self):
        lab, _, _ = diag.gauge.load_lab_stack()
        windows = {"c4_val": torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]),
                   "wikitext2_val": torch.tensor([[7, 6, 5, 4]])}

        class Backbone(nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.embed_tokens = nn.Embedding.from_pretrained(logits)

            def forward(self, input_ids, use_cache=False):
                return SimpleNamespace(last_hidden_state=self.embed_tokens(input_ids))

        class ToyLM(nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.model = Backbone(logits)
                self.lm_head = nn.Linear(8, 8, bias=False)
                self.lm_head.weight = nn.Parameter(torch.eye(8), requires_grad=False)

        teacher = ToyLM(torch.zeros(8, 8))
        student_logits = torch.zeros(8, 8)
        # The first row has a divergence that is excluded. The last row is included.
        student_logits[0, 1] = 9.0
        student_logits[1, 1] = 0.5
        student_logits[3, 1] = 4.0
        student = ToyLM(student_logits)
        cache = lab.cache_eval_teacher(teacher, windows, "cpu", 2)
        expected = lab.evaluate(student, teacher, windows, cache, device="cpu", vocab_size=8, batch_size=2,
                                chunk_positions=3, return_sequence_kl=True)
        per_domain = []
        for domain, ids in windows.items():
            kl, entropy = diag.projected_token_metrics(
                lab.final_hidden(student, ids), cache[domain], student.lm_head.weight, teacher.lm_head.weight,
                compute_entropy=True, chunk_positions=3,
            )
            self.assertEqual(kl.shape, (len(ids), 3))
            self.assertEqual(kl.numel(), expected["by_domain"][domain]["token_count"])
            self.assertAlmostEqual(kl.double().mean().item(), expected["by_domain"][domain]["sink_kl"], places=7)
            torch.testing.assert_close(entropy, torch.full_like(kl, math.log(8.0)))
            per_domain.append(kl.double().mean(-1))
            if domain == "c4_val":
                self.assertGreater(kl[0, -1].item(), 0.5)
                self.assertLess(kl[0, 0].item(), 0.1)
        torch.testing.assert_close(torch.cat(per_domain), torch.tensor(expected["sequence_kl"], dtype=torch.float64))
        decoded = ["word", "then", "7", " = ", "answer", "$20"]
        self.assertEqual(diag.target_roles(decoded),
                         ["other_digit", "math_operator", "reasoning_syntax", "result_digit", "other_prose"])


class GhostGradientTests(TorchTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lab, _, _ = diag.gauge.load_lab_stack()

    def test_gradient_hook_matches_autograd_before_latent_clip(self):
        rng = torch.Generator().manual_seed(15)
        module = self.lab.Q10Linear(torch.randn(7, 128, generator=rng), "hard_ste").train()
        with torch.no_grad():
            module.w_lat.fill_(2 * module.lat_clip)
        module.requires_grad_(False)
        x = torch.randn(2, 3, 128, generator=rng)
        probe = torch.randn(2, 3, 7, generator=rng)
        accumulator = torch.zeros(7, 128)
        handle = module.register_forward_hook(diag.effective_weight_gradient_hook(accumulator))
        try:
            (module(x).tanh() * probe).sum().backward()
        finally:
            handle.remove()

        weight = module.effective_weight().detach().requires_grad_(True)
        expected, = torch.autograd.grad((F.linear(x, weight).tanh() * probe).sum(), weight)
        self.assertGreater(expected.abs().max().item(), 1e-3)
        self.assertLess((accumulator - expected).abs().max().item(), 1e-5)
        self.assertIsNone(module.w_lat.grad)

    def test_identical_ns5_matrices_have_unit_overlap(self):
        rng = torch.Generator().manual_seed(16)
        direction = diag.ns5(torch.randn(128, 32, generator=rng), self.lab)
        bases = diag.singular_bases(direction, 16)
        overlap = diag.top_k_overlap(bases, bases, (16, 64))
        self.assertAlmostEqual(overlap["16"]["left"], 1.0, places=6)
        self.assertAlmostEqual(overlap["16"]["right"], 1.0, places=6)
        self.assertIsNone(overlap["64"])

    def test_dead_gradients_rotate_ns5_subspaces(self):
        gradient = torch.zeros(32, 256)
        dead_rows = torch.arange(16)
        live_rows = torch.arange(16, 32)
        gradient[dead_rows, dead_rows] = 1e4
        gradient[live_rows, 128 + live_rows] = 1.0
        scales = torch.ones(32, 2)
        scales[dead_rows, 0] = 1e-10
        report = diag.ghost_metrics(gradient, scales, (0.01, 0.05), self.lab, ranks=(16,))
        sat02 = report["variants"]["sat"]["0.02"]
        self.assertAlmostEqual(report["dead_block_frac_tau02"], 0.25)
        self.assertGreater(report["dead_grad_energy_frac"], 0.99)
        self.assertGreater(report["dead_ns5_energy_frac_p0"], 0.90)
        self.assertLess(report["dead_ns5_energy_frac_sat02"], 0.01)
        self.assertLess(sat02["top_k_overlap"]["16"]["left"], 0.01)
        self.assertLess(sat02["top_k_overlap"]["16"]["right"], 0.01)
        self.assertEqual(diag.ghost_decision(sat02["frob_cos"]), "B1_POLLUTION")
        self.assertEqual(diag.ghost_decision(0.90), "INTERMEDIATE")
        self.assertEqual(diag.ghost_decision(0.98), "B2_SAFE")
        json.dumps(report, allow_nan=False)

    def test_ghost_metrics_bucket_alignment_sign_reversal(self):
        group_size = self.lab.GROUP_SIZE
        # Repeated columns give a positive rank-two gradient with one dead group.
        gradient = torch.tensor([[1.0, 1.0], [0.375, 1.0]]).repeat_interleave(group_size, dim=1)
        scales = torch.tensor([[1.0, 0.005], [1.5, 2.0]])
        report = diag.ghost_metrics(gradient, scales, (), self.lab, ranks=(1, 2))

        alignment = report["bucket_alignment"]
        self.assertEqual(set(alignment), {"p0", "p1", "sat02"})
        for variant, buckets in alignment.items():
            self.assertEqual(set(buckets), {"dead", "q1", "q4"})
            for name, stats in buckets.items():
                with self.subTest(variant=variant, bucket=name):
                    same_sign = variant == "p0" or name == "q4"
                    self.assertEqual(stats["count"], group_size)
                    self.assertAlmostEqual(stats["grad_cos"], 1.0 if same_sign else -1.0, places=12)
                    self.assertEqual(stats["sign_agree"], float(same_sign))

        weights = (scales / scales.median()).repeat_interleave(group_size, dim=1)
        p1_energy = diag.ns5(gradient * weights, self.lab).double().square()
        self.assertAlmostEqual(report["dead_ns5_energy_frac_p1"],
                               float(p1_energy[0, group_size:].sum() / p1_energy.sum()), places=12)


class CliTests(unittest.TestCase):
    def test_both_diagnostic_modes_can_run_together(self):
        args = diag.parse_args([
            "--run-token-and-attn", "--run-ns5-ghost", "--teacher", "teacher",
            "--eval-splits", "windows", "--ghost-student", "checkpoint", "--output", "report.json",
        ])
        self.assertTrue(args.run_token_and_attn)
        self.assertTrue(args.run_ns5_ghost)
        self.assertFalse(args.skip_rtn)
        self.assertEqual(args.ghost_seqs, 4)
        self.assertEqual(args.domains, ("c4_val", "gsm8k_val"))
        self.assertEqual(args.layers, (0, 7, 14, 21, 27))


if __name__ == "__main__":
    unittest.main()
