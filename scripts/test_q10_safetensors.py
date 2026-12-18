#!/usr/bin/env python3
"""Tiny CPU integration tests for lossless Q1_0 checkpoint export."""

import ast
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers import Qwen3Config, Qwen3ForCausalLM

import export_q10_safetensors as exporter
import load_q10_safetensors as loader
from make_tier0_rtn_seed import load_lab_stack


class Q10SafetensorsTest(unittest.TestCase):
    @classmethod
    @torch.no_grad()
    def setUpClass(cls):
        cls.lab, _, cls.quarot, cls.baseline = load_lab_stack()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            config = Qwen3Config(
                hidden_size=256, intermediate_size=512, vocab_size=512, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=128, tie_word_embeddings=True,
            )
            cls.teacher = Qwen3ForCausalLM(config).eval().bfloat16()

    @torch.no_grad()
    def make_checkpoint(self, directory, *, unrotated=False):
        self.teacher.config.save_pretrained(directory)
        # Restore only the checkpoint and the teacher config in both verifier and loader.
        student = self.quarot.prepare_quarot_student(self.teacher, "hard_ste", freeze_vocab_signs=not unrotated)
        if unrotated:
            self.quarot.convert_tied_vocab_to_unrotated_teacher(student, self.teacher, lab=self.lab)
        for name in self.lab.norm_paths(student):
            norm = student.get_submodule(name)
            norm.log_gain.copy_(torch.linspace(-0.23, 0.16, norm.log_gain.numel()))
        for module in self.lab.quantized_modules(student):
            module.phi.fill_(0.127)
            module.hard_eval = True
        # The hard latent forward maps both signed zero values to +1.
        student.model.layers[0].self_attn.q_proj.w_lat[0, 0, :2] = torch.tensor([0.0, -0.0])
        checkpoint = directory / "checkpoint.pt"
        self.baseline.save_checkpoint(checkpoint, student, tokens=123, steps=1)
        return student, checkpoint

    @torch.no_grad()
    def test_checkpoint_roundtrip(self):
        for unrotated in (False, True):
            with self.subTest(unrotated=unrotated), TemporaryDirectory() as name:
                directory = Path(name)
                student, checkpoint = self.make_checkpoint(directory, unrotated=unrotated)
                output = directory / "model.safetensors"
                stdout = StringIO()
                with redirect_stdout(stdout):
                    exporter.main(["--checkpoint", str(checkpoint), "--teacher", str(directory),
                                   "--output", str(output), "--base-model-id", "example/tiny-qwen3"])
                receipt = json.loads(stdout.getvalue())

                # Each layer has 589,824 matrix elements, and the vocabulary has 131,072.
                expected_bytes = dict(body_signs_bytes=147_456, body_scales_bytes=18_432,
                                      vocab_bytes=18_432, norm_bytes=7_168, total_payload_bytes=191_488)
                expected_metadata = dict(
                    format="qwen3_q10_quarot_v1", base_model="example/tiny-qwen3", group_size="128",
                    vocab_size="512", quarot_r1="true", unrotated_vocab=str(unrotated).lower(),
                    tied_vocab="true", exact_payload_bytes="191488",
                )
                with redirect_stdout(stdout := StringIO()):
                    loader.main(["--model", str(output), "--inspect-only"])
                census = json.loads(stdout.getvalue())
                self.assertEqual(census, dict(**expected_bytes, metadata=expected_metadata,
                                              file_size_bytes=output.stat().st_size))
                self.assertEqual(receipt["byte_census"], expected_bytes)
                self.assertEqual(receipt["metadata"], expected_metadata)
                self.assertEqual(receipt["file_size_bytes"], census["file_size_bytes"])
                self.assertEqual(receipt["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
                self.assertEqual(receipt["max_abs_weight_diff"], 0.0)
                self.assertEqual(receipt["max_abs_logit_diff"], 0.0)

                matrix_names = [*self.lab.body_paths(student), "model.embed_tokens"]
                with safe_open(output, framework="pt") as archive:
                    self.assertEqual(len(archive.keys()), 15 * 2 + 9)
                    self.assertEqual(sum(archive.get_tensor(key).nbytes for key in archive.keys()), 191_488)
                    for key in matrix_names:
                        module = student.get_submodule(key)
                        signs = archive.get_tensor(f"{key}.q10_signs")
                        scales = archive.get_tensor(f"{key}.q10_scales")
                        self.assertTrue(torch.equal(scales.view(torch.int16), module.scales().half().view(torch.int16)))
                        unpacked = loader.unpack_q10_weight(signs, scales, dtype=torch.float32)
                        self.assertTrue(torch.equal(unpacked, module.effective_weight(dtype=torch.float32)), key)

                model = loader.load_q10_qwen3(output, directory, local_files_only=True)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                self.assertFalse(model.training)
                self.assertEqual(model.model.norm.rotate_output, not unrotated)
                self.assertEqual(model.model.norm.norm.weight.dtype, torch.float32)

    def test_atomic_output_and_no_verify_flag(self):
        with TemporaryDirectory() as name:
            directory = Path(name)
            _, checkpoint = self.make_checkpoint(directory)
            output = directory / "model.safetensors"
            output.write_bytes(b"existing output")
            args = ["--checkpoint", str(checkpoint), "--teacher", str(directory), "--output", str(output)]
            with patch.object(exporter, "_verify_parity", side_effect=RuntimeError("test failure")) as verify:
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    exporter.main(args)
                self.assertEqual(output.read_bytes(), b"existing output")
                verify.assert_called_once()
                verify.reset_mock()
                with redirect_stdout(stdout := StringIO()):
                    exporter.main([*args, "--no-verify-parity"])
                verify.assert_not_called()
            self.assertIsNone(json.loads(stdout.getvalue())["max_abs_logit_diff"])
            self.assertEqual(list(directory.glob("*.tmp")), [])

    def test_lsb_first_and_fwht(self):
        packed = torch.tensor([[1, 128] * 8 + [0, 255] * 8], dtype=torch.uint8)
        scales = torch.tensor([[0.25, 0.75]], dtype=torch.float16)
        signs = self.lab.unpack_q10_signs(packed, 1, 256).flatten()
        self.assertEqual(torch.where(signs[:16] > 0)[0].tolist(), [0, 15])
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            actual = loader.unpack_q10_weight(packed, scales, dtype=dtype)[0]
            expected = (signs.reshape(2, -1) * scales.float().T).flatten().to(dtype)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(loader.fwht(actual), self.quarot.fwht(actual)))

    def test_public_loader_has_only_public_dependencies(self):
        source = Path(loader.__file__).read_text()
        modules = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                modules.add(node.module.split(".")[0])
        self.assertLessEqual(modules, {"__future__", "argparse", "json", "math", "pathlib",
                                       "torch", "safetensors", "transformers"})
        for private in ("binary17b_lab", "quarot_q10", "make_tier0", "run_wave", "staging", "h" + "8_ref",
                        "/" + "root/", "/" + "home/", "/" + "mnt/",
                        "auto" + "dl", "ste" + "phen", "sch" + "k"):
            self.assertNotIn(private, source.lower())


if __name__ == "__main__":
    unittest.main()
