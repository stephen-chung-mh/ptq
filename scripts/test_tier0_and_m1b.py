#!/usr/bin/env python3
"""Tiny CPU integration checks for the Tier-0 seed and M1b diagnostic."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import diag_m1b_baldassi_kappa as m1b
import make_tier0_rtn_seed as tier0


class Tier0AndM1bTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab, cls.gguf, cls.quarot, cls.baseline = tier0.load_lab_stack()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(2)
        config = Qwen3Config(vocab_size=512, hidden_size=256, intermediate_size=512,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=128, tie_word_embeddings=True, use_cache=False)
        cls.teacher = Qwen3ForCausalLM(config).to(torch.bfloat16).eval().requires_grad_(False)
        # Each unrotated RTN group has an exactly representable mean, with several scale quartiles.
        for path in cls.lab.body_paths(cls.teacher):
            weight = cls.teacher.get_submodule(path).weight
            signs = cls.lab.sign_nz(weight).view(-1, 128)
            scale = (torch.arange(len(signs)) % 16 + 1) / 256
            weight.copy_((signs * scale[:, None]).reshape_as(weight))

    def test_seed_cli_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            teacher_dir = directory / "teacher"
            checkpoint = directory / "seed.pt"
            self.teacher.save_pretrained(teacher_dir)
            output = StringIO()
            with redirect_stdout(output):
                tier0.main(["--teacher", str(teacher_dir), "--output", str(checkpoint),
                            "--vocab-size", "512", "--lat-clip", "2.5"])

            summary = json.loads(output.getvalue())
            self.assertEqual(summary["tokens"], 0)
            self.assertEqual(summary["size_bytes"], checkpoint.stat().st_size)
            self.assertIs(summary["unrotate_dryrun_ok"], True)
            restored, ancestry = self.baseline.restore_checkpoint_student(
                checkpoint, teacher_dir, freeze_vocab_signs=True,
            )
            self.assertEqual(ancestry, dict(mode="hard_ste", quarot=True, quantize_vocab=True,
                                           freeze_vocab_signs=True, unrotated_vocab=False,
                                           tokens=0, steps=0, checkpoint_vocab_size=512))
            self.assertEqual(summary["ancestry"], ancestry)
            self.assertTrue(all(m.phase == "hard" for m in self.lab.quantized_modules(restored)))
            archive = torch.load(checkpoint, weights_only=True, mmap=True)
            self.assertIsNone(archive["optimizer_state"])
            census = self.lab.q10_byte_census(restored)
            self.assertEqual(census["total_bytes"], summary["q10_payload_bytes"])
            with torch.no_grad(), m1b.materialized_body(restored, self.lab, self.gguf) as (body, parity):
                self.assertEqual(len(body), 14)
                self.assertEqual(parity, 0.0)
            self.quarot.convert_tied_vocab_to_unrotated_teacher(
                restored, self.teacher, lab=self.lab, init_scale_mult=1.0, lat_clip=2.5,
            )
            self.assertEqual(self.lab.q10_byte_census(restored), census)
            self.assertIs(restored.lm_head, restored.model.embed_tokens)
            self.assertFalse(restored.model.norm.rotate_output)

    def test_eval_panel_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            splits, output = directory / "splits.pt", directory / "report.json"
            rows = torch.zeros((32, 512), dtype=torch.int32)
            torch.save({domain: rows for domain in m1b.DOMAINS}, splits)
            argv = ["--teacher", str(directory), "--checkpoint", str(directory / "seed.pt"),
                    "--eval-splits", str(splits), "--output", str(output), "--vocab-size", "512",
                    "--device", "cpu"]

            for seq_len, per_domain, flags in (
                (512, 32, []),
                (4, 2, ["--eval-seq-len", "4", "--eval-seqs-per-domain", "2"]),
            ):
                with (
                    self.subTest(flags=flags),
                    patch.object(self.baseline.Qwen3ForCausalLM, "from_pretrained", return_value=self.teacher),
                    patch.object(self.baseline, "restore_checkpoint_student", return_value=(self.teacher, {})),
                    patch.object(m1b, "measure", return_value={"kl_base": {"overall": 0.0},
                                                               "restored_max_abs_kl_diff": 0.0}) as measure,
                    redirect_stdout(StringIO()),
                ):
                    m1b.main([*argv, *flags])
                    windows = measure.call_args.args[5]
                    self.assertEqual({domain: ids.shape for domain, ids in windows.items()},
                                     {domain: (per_domain, seq_len) for domain in m1b.DOMAINS})
                    settings = json.loads(output.read_text())["settings"]
                    self.assertEqual(settings["eval_seq_len"], seq_len)
                    self.assertEqual(settings["eval_seqs_per_domain"], per_domain)

            for flag in ("--eval-seq-len", "--eval-seqs-per-domain"):
                for value in ("0", "-1"):
                    with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()) as stderr:
                        with self.assertRaises(SystemExit) as exc:
                            m1b.main([*argv, flag, value])
                        self.assertEqual(exc.exception.code, 2)
                        self.assertIn("--eval-seq-len and --eval-seqs-per-domain must be positive",
                                      stderr.getvalue())

    def test_sorted_quantile_matches_linear_interpolation(self):
        values = torch.tensor([4.2, 0.5, 6.0, 3.0, 0.5, 1.2, 2.4], dtype=torch.float64)
        qs = values.new_tensor([0.0, 0.13, 0.25, 0.5, 0.75, 1.0])
        for size in (1, 6, 7):
            with self.subTest(size=size):
                data = values[:size]
                torch.testing.assert_close(m1b.sorted_quantile(data, qs),
                                           torch.quantile(data, qs, interpolation="linear"),
                                           atol=1e-12, rtol=0)
                torch.testing.assert_close(m1b.sorted_quantile(data, 0.5),
                                           torch.quantile(data, 0.5, interpolation="linear"),
                                           atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_exact_hamming_algebra_and_restoration(self):
        lab = self.lab
        student = lab.prepare_student(self.teacher, "ctrl_zeroflip").eval()
        with m1b.materialized_body(student, lab, self.gguf) as (body, parity):
            self.assertEqual(parity, 0.0)
            self.assertEqual(len(body), 14)
            original = {m.path: m.weight.clone() for m in body}
            scale_sq = {m.path: m.scales.double().square() for m in body}
            w2_total, _ = m1b.body_norms(body, scale_sq)
            self.assertEqual(w2_total, sum(m.weight.double().square().sum().item() for m in body))

            eps, seed = 0.01, 2
            with m1b.hamming_perturbation(body, scale_sq, eps, seed) as result:
                dw2, n_flipped, n_eligible = result
                direct_dw2 = sum((m.weight.double() - original[m.path].double()).square().sum().item()
                                 for m in body)
                self.assertEqual(dw2, direct_dw2)
                self.assertEqual(n_flipped, sum(m.weight.ne(original[m.path]).sum().item() for m in body))
                self.assertEqual(n_eligible, sum(m.weight.numel() for m in body))
            with self.assertRaisesRegex(RuntimeError, "synthetic evaluation failure"):
                with m1b.hamming_perturbation(body, scale_sq, eps, seed) as repeated:
                    self.assertEqual(repeated, result)
                    raise RuntimeError("synthetic evaluation failure")
            for matrix in body:
                self.assertTrue(torch.equal(matrix.weight, original[matrix.path]))

        windows = {domain: torch.tensor([[2, 5, 13, 29]]) for domain in m1b.DOMAINS}
        args = SimpleNamespace(device="cpu", eval_batch_size=1, vocab_size=512, kl_chunk_positions=4,
                               bonsai_gguf=None, eps=(eps,), strat_eps=eps, seeds=(seed,))
        report = m1b.measure(lab, self.gguf, self.quarot, student, deepcopy(self.teacher), windows, args)
        self.assertEqual(report["w2_total"], w2_total)
        self.assertEqual(report["max_abs_kl_diff"], 0.0)
        self.assertEqual(report["restored_max_abs_kl_diff"], 0.0)
        self.assertEqual(report["restored_materialized_max_abs_kl_diff"], 0.0)
        uniform = report["uniform"][0]["per_seed"][0]
        self.assertEqual(uniform["dw2"], dw2)
        self.assertEqual(uniform["rel_dw2"], dw2 / w2_total)
        self.assertEqual(uniform["kappa_ham"], uniform["delta_kl"] / uniform["rel_dw2"])
        for name, sweep in report["stratified"].items():
            row = sweep["per_seed"][0]
            family = name.split("_")[0]
            self.assertEqual(row["rel_dw2_family"], row["dw2"] / report["w2_family"][family])
            self.assertEqual(row["kappa_ham_total"], row["delta_kl"] / row["rel_dw2_total"])
        expansion = report["scale_expansion"]["unrotated_teacher"]
        self.assertEqual(set(expansion["by_matrix"].values()), {1.0})
        for entry in (*expansion["by_family"].values(), *expansion["by_projection"].values()):
            self.assertEqual(entry, dict(median=1.0, min=1.0, max=1.0))
        for entry in expansion["products"].values():
            self.assertEqual(entry["product_of_projection_medians"], 1.0)

    def test_gguf_block_scales_and_lsb_first_signs(self):
        gguf = self.gguf
        raw = struct.pack("<e16se16s", 0.125, bytes([1]) * 16, 0.375, bytes([128]) * 16)
        offset, data_start = 32, 64
        info = gguf.TensorInfo("blk.0.attn_q.weight", (256, 1), gguf.Q1_0, offset)
        signs, scales = m1b.gguf_signs_and_scales(BytesIO(bytes(data_start + offset) + raw),
                                                   data_start, info, gguf)
        self.assertEqual(signs.dtype, torch.int8)
        self.assertTrue(torch.equal(scales, torch.tensor([[0.125, 0.375]])))
        self.assertEqual(torch.where(signs[0] == 1)[0].tolist(),
                         list(range(0, 128, 8)) + list(range(135, 256, 8)))


if __name__ == "__main__":
    unittest.main()
