#!/usr/bin/env python3
"""Tiny CPU integration tests for the public VQ512 safetensors loader."""

from __future__ import annotations

from contextlib import redirect_stdout
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

import load_vq512_safetensors as loader


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
LAYER_NORMS = (
    "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
)


def _pack_9bit(values: torch.Tensor) -> torch.Tensor:
    flat = values.reshape(-1).tolist()
    packed = bytearray((len(flat) * 9 + 7) // 8)
    for index, value in enumerate(flat):
        bit_offset = index * 9
        byte_offset, shift = divmod(bit_offset, 8)
        packed[byte_offset] |= (int(value) << shift) & 255
        packed[byte_offset + 1] |= int(value) >> (8 - shift)
    return torch.tensor(list(packed), dtype=torch.uint8)


def _decoded_matrix(indices, codebook, scales, rows, cols, dtype):
    return (codebook[indices].float().reshape(rows, cols) * scales.float().reshape(rows, 1)).to(dtype)


def _write_fixture(directory: Path):
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
        tie_word_embeddings=True,
        attention_bias=False,
        use_cache=False,
    )
    config.save_pretrained(directory)
    torch.manual_seed(91)
    tensors = {}
    matrices = []
    expected_weights = {}

    with torch.device("meta"):
        shape_model = Qwen3ForCausalLM(config)
    for layer in range(config.num_hidden_layers):
        for projection in PROJECTIONS:
            path = f"model.layers.{layer}.{projection}"
            rows, cols = shape_model.get_submodule(path).weight.shape
            count = rows * (cols // 8)
            indices = torch.randint(0, 512, (count,), dtype=torch.int64)
            codebook = torch.randn(512, 8).mul_(0.35).half()
            scales = torch.rand(rows).mul_(0.3).add_(0.2).half()
            prefix = path
            indices_key = f"{prefix}.indices"
            scales_key = f"{prefix}.scales"
            codebook_key = f"{prefix}.codebook"
            tensors[indices_key] = _pack_9bit(indices)
            tensors[scales_key] = scales
            tensors[codebook_key] = codebook
            matrices.append({
                "path": path,
                "shape": [rows, cols],
                "indices_key": indices_key,
                "scales_key": scales_key,
                "codebook_key": codebook_key,
                "kind": "vq512",
            })
            expected_weights[path] = _decoded_matrix(indices, codebook, scales, rows, cols, torch.bfloat16)

    membership = torch.zeros(config.vocab_size, dtype=torch.bool)
    membership[:32] = True
    tensors["vocab.membership"] = torch.tensor(
        [sum(int(membership[start + bit]) << bit for bit in range(8))
         for start in range(0, config.vocab_size, 8)],
        dtype=torch.uint8,
    )
    expected_vocab = torch.empty((config.vocab_size, config.hidden_size), dtype=torch.bfloat16)
    for group, group_rows, codebook_size, kind in (
        (512, torch.where(membership)[0], 512, "vq512"),
        (256, torch.where(~membership)[0], 256, "vq256"),
    ):
        row_count = len(group_rows)
        cols = config.hidden_size
        count = row_count * (cols // 8)
        indices = torch.randint(0, codebook_size, (count,), dtype=torch.int64)
        codebook = torch.randn(codebook_size, 8).mul_(0.35).half()
        scales = torch.rand(row_count).mul_(0.3).add_(0.2).half()
        codebook_key = f"vocab.k{group}.codebook"
        indices_key = f"vocab.{group}.0.indices"
        scales_key = f"vocab.{group}.0.scales"
        tensors[codebook_key] = codebook
        tensors[indices_key] = _pack_9bit(indices) if group == 512 else indices.to(torch.uint8)
        tensors[scales_key] = scales
        matrices.append({
            "path": "model.embed_tokens",
            "shape": [row_count, cols],
            "indices_key": indices_key,
            "scales_key": scales_key,
            "codebook_key": codebook_key,
            "kind": kind,
            "row_start": 0,
            "row_end": row_count,
            "vocab_group": group,
        })
        expected_vocab[group_rows] = _decoded_matrix(
            indices, codebook, scales, row_count, cols, torch.bfloat16,
        )

    norms = []
    expected_norms = {}
    for layer in range(config.num_hidden_layers):
        for name in LAYER_NORMS:
            path = f"model.layers.{layer}.{name}"
            module = shape_model.get_submodule(path)
            key = f"norm_{len(norms):03d}"
            weight = torch.rand(module.weight.shape, dtype=torch.float32).add_(0.5)
            tensors[key] = weight
            norms.append({"path": path, "tensor_key": key})
            expected_norms[path] = weight
    final_key = f"norm_{len(norms):03d}"
    final_weight = torch.rand(config.hidden_size, dtype=torch.float32).add_(0.5)
    tensors[final_key] = final_weight
    norms.append({"path": "model.norm.norm", "tensor_key": final_key})
    expected_norms["model.norm.norm"] = final_weight

    exact_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    metadata = {
        "codec_name": "vq512_row",
        "rotation_basis": "quarot_absorbable",
        "runtime_fwht_count": 2,
        "down_fwht": False,
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "vocab_k512_rows": 32,
        "matrix_manifest": matrices,
        "norm_manifest": norms,
        "exact_packed_payload_bytes": exact_bytes,
        "packed_tensor_names": sorted(set(tensors) - {entry["tensor_key"] for entry in norms}),
        "norm_tensor_names": [entry["tensor_key"] for entry in norms],
    }
    output = directory / "tiny.safetensors"
    save_file(tensors, str(output), metadata={"e1_metadata": json.dumps(metadata, sort_keys=True)})
    return config, output, tensors, metadata, expected_weights, expected_vocab, expected_norms


class VQ512SafetensorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_header_census_and_tamper_detection(self):
        with TemporaryDirectory() as name:
            directory = Path(name)
            _config, path, tensors, metadata, *_ = _write_fixture(directory)
            census = loader.inspect_vq512_safetensors(path)
            expected_body_indices = sum(
                tensor.numel() for key, tensor in tensors.items()
                if key.startswith("model.layers.") and key.endswith(".indices")
            )
            expected_body_codebooks = sum(
                tensor.numel() * tensor.element_size() for key, tensor in tensors.items()
                if key.startswith("model.layers.") and key.endswith(".codebook")
            )
            expected_body_scales = sum(
                tensor.numel() * tensor.element_size() for key, tensor in tensors.items()
                if key.startswith("model.layers.") and key.endswith(".scales")
            )
            norm_keys = {entry["tensor_key"] for entry in metadata["norm_manifest"]}
            expected_norms = sum(tensors[key].numel() * tensors[key].element_size() for key in norm_keys)
            expected_vocab = sum(
                tensor.numel() * tensor.element_size() for key, tensor in tensors.items()
                if key == "vocab.membership" or key.startswith("vocab.")
            )
            self.assertEqual(census["body_9bit_indices_bytes"], expected_body_indices)
            self.assertEqual(census["body_codebooks_bytes"], expected_body_codebooks)
            self.assertEqual(census["body_fp16_row_scales_bytes"], expected_body_scales)
            self.assertEqual(census["vocab_bytes"], expected_vocab)
            self.assertEqual(census["norm_bytes"], expected_norms)
            self.assertEqual(census["total_payload_bytes"], metadata["exact_packed_payload_bytes"])
            self.assertEqual(census["total_payload_bytes"], sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            ))
            self.assertEqual(census["file_size_bytes"], path.stat().st_size)

            wrong_count = dict(metadata, exact_packed_payload_bytes=metadata["exact_packed_payload_bytes"] + 1)
            wrong_path = directory / "wrong-count.safetensors"
            save_file(tensors, str(wrong_path), metadata={"e1_metadata": json.dumps(wrong_count)})
            with self.assertRaisesRegex(ValueError, "exact_packed_payload_bytes"):
                loader.inspect_vq512_safetensors(wrong_path)

            missing = dict(tensors)
            missing.pop("model.layers.0.self_attn.q_proj.indices")
            missing_path = directory / "missing-key.safetensors"
            save_file(missing, str(missing_path), metadata={"e1_metadata": json.dumps(metadata)})
            with self.assertRaisesRegex(ValueError, "Missing VQ512 tensor"):
                loader.inspect_vq512_safetensors(missing_path)

    def test_nine_bit_roundtrip_for_partial_bytes(self):
        for count in (0, 1, 2, 7, 8, 9, 15, 16, 31):
            values = torch.arange(count, dtype=torch.int64).mul_(37).remainder_(512)
            packed = _pack_9bit(values)
            unpacked = loader.unpack_9bit_indices(packed, count)
            self.assertTrue(torch.equal(unpacked.to(torch.int64), values))

    @torch.no_grad()
    def test_dense_weight_and_logit_parity_and_cli(self):
        with TemporaryDirectory() as name:
            directory = Path(name)
            config, path, _tensors, _metadata, expected_weights, expected_vocab, expected_norms = _write_fixture(directory)
            reference = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
            reference.model.rotary_emb = type(reference.model.rotary_emb)(config)
            for matrix_path, weight in expected_weights.items():
                reference.get_submodule(matrix_path).weight.copy_(weight)
            reference.model.embed_tokens.weight.copy_(expected_vocab)
            for norm_path, weight in expected_norms.items():
                if norm_path == "model.norm.norm":
                    original_norm = reference.model.norm
                    final_norm = loader._RMSNorm(weight.clone(), original_norm.variance_epsilon)
                    reference.model.norm = loader.RotatedFinalRMSNorm(final_norm, rotate_output=True)
                else:
                    original_norm = reference.get_submodule(norm_path)
                    dense_norm = loader._RMSNorm(weight.clone(), original_norm.variance_epsilon)
                    reference.set_submodule(norm_path, dense_norm)
            reference.lm_head.weight = reference.model.embed_tokens.weight

            loaded = loader.load_vq512_qwen3(path, directory, local_files_only=True)
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            self.assertFalse(loaded.training)
            self.assertTrue(loaded.model.norm.rotate_output)
            self.assertEqual(loaded.model.norm.norm.weight.dtype, torch.float32)

            reference_parameters = dict(reference.named_parameters())
            loaded_parameters = dict(loaded.named_parameters())
            self.assertEqual(reference_parameters.keys(), loaded_parameters.keys())
            max_abs_weight_diff = max(
                float((reference_parameters[key].float() - loaded_parameters[key].float()).abs().max())
                for key in reference_parameters
            )
            self.assertEqual(max_abs_weight_diff, 0.0)

            tokens = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]], dtype=torch.long)
            reference_logits = reference(input_ids=tokens, use_cache=False).logits
            loaded_logits = loaded(input_ids=tokens, use_cache=False).logits
            max_abs_logit_diff = float((reference_logits.float() - loaded_logits.float()).abs().max())
            self.assertEqual(max_abs_logit_diff, 0.0)

            stdout = StringIO()
            with redirect_stdout(stdout):
                loader.main(["--model", str(path), "--inspect-only"])
            self.assertEqual(json.loads(stdout.getvalue())["total_payload_bytes"],
                             loader.inspect_vq512_safetensors(path)["total_payload_bytes"])


if __name__ == "__main__":
    unittest.main()
