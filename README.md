# ptq

A repository for agent research documents and models on post-training quantization (PTQ) for the [rStation Post-Training Quantization problem](https://rstation.ai/problems/post_training_quantization).

## Released Models

### `Qwen3-1.7B` Exact 1-Bit (`Q1_0`, $g = 128$, `242,357,152 B` payload) — Release `v0.5422-qwen3-1.7b-q10`

- **Download (pickle-free `.safetensors`, `242,413,736` bytes / `231.18 MiB`; `56,576 B` header + `8 B` header length + `242,357,152 B` payload):**  
  `https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors`
- **SHA-256:** `22cb9eb56f7006b85f2d88e999392fc919da23f8e823c674d696861f9845c153`
- **Base architecture & execution format:** `Qwen/Qwen3-1.7B` (28 layers, hidden size 2048, tied vocabulary 151,669, QuaRot-R1 residual rotation, group-128 1-bit signs + FP16 scales, FP32 RMSNorms). The `.safetensors` container preserves the exact `Q1_0` packed byte layout and is materialized into dense BF16/FP32 tensors via the custom rotated-norm PyTorch loader (`load_q10_safetensors.py`); native GGUF runtime execution requires fusing or inverting the online final Hadamard rotation.
- **Exact byte census (`242,357,152` payload bytes, matching Bonsai-1.7B-Q1_0 byte-for-byte):**
  - Body signs (`196` projections): `176,160,768 B`
  - Body FP16 scales (`11,010,048` groups): `22,020,096 B`
  - Tied `embed_tokens` / `lm_head` (`2,426,704` groups): `43,680,672 B`
  - FP32 RMSNorm weights (`113` tensors): `495,616 B`
- **Export parity:** `max_abs_weight_diff = 0.0`, `max_abs_logit_diff = 0.0`, standalone save/restore hard-KL drift `= 0.0`.

#### Verified Metrics (Zero GSM8K Training Data; Pre-SFT; Paired Bootstrap 95% CIs)

| Metric | This Release (`v0.5422`) | Reference (`Bonsai-1.7B-Q1_0`) | Paired $\Delta$ (95% CI) |
|---|---:|---:|---:|
| Exact `Q1_0` payload | `242,357,152 B` | `242,357,152 B` | `0 B` |
| 4-domain Hard KL (128 seqs x 512 tok) | `0.542248` | `0.503303` | `+0.0389` (`[+0.0238, +0.0569]`) |
| `c4_val` KL / Krylov PPL / `PPL(T_fit)` | `0.5237` / `31.92` / `29.93` | `0.5331` / `33.32` / `30.71` | KL `-0.0095` (`[-0.0512, +0.0492]`, parity, 23/32 wins) |
| `wikitext2_val` KL / Krylov PPL / `PPL(T_fit)` | `0.7024` / `23.69` / `21.83` | `0.6814` / `25.88` / `23.47` | PPL `-2.19` (`[-3.36, -0.98]`, `p=0.0006`) |
| `gsm8k_val` KL / `mmlu_val` KL | `0.4673` / `0.4756` | `0.3559` / `0.4428` | `+0.1119` / `+0.0325` |
| Discrete `2048`-window PPL (WT2 / C4) | `21.54` / `24.24` | `21.85` / `23.37` | WT2 `-0.303` (`[-0.597, +0.005]`, `p=0.0525`); C4 `+0.864` (`[+0.098, +1.751]`) |
| Sealed pre-SFT `GSM807` (`cap=512`) | `133 / 807` (`16.48%`) | `434 / 807` (`53.78%`) | `-301` items |
| Baldassi Hamming Curvature $\bar{\kappa}_{\text{Ham}}(1\%)$ / $\kappa_{\text{Ham}}(1\%)$ ($n=3$, sample SD) | `1.544 ± 0.065` / `1.585 ± 0.124` | `2.157 ± 0.044` / `2.157 ± 0.044` | Welch `t = 13.55, p = 3.6e-4` |

## Self-Contained Reproduction Codebase

This repository includes the complete, self-contained training, recentering, diagnostic, and evaluation code (requiring only Python 3.10+, standard library, `torch`, `safetensors`, `transformers`, `numpy`, and `matplotlib`, with no external repository dependencies):

- `src/`: Core exact `Q1_0` quantization, `QuaRot-R1` FWHT rotation, `GGUF` dequantizer, and sharded FP32 EMA-`NS5` / Tikhonov optimizer (`binary17b_lab.py`, `wave5_fast_ops.py`, `quarot_q10.py`, `gguf_q10.py`, `wave23_gird.py`, `bcs_qat.py`).
- `scripts/`: 2-GPU DDP trainer (`run_wave5_v2_ddp.py`, `run_wave23_gird.py`), zero-drift scale recenterer (`recenter_scales_v2.py`), gauge-invariant per-head and post-`q_norm` NSR audit (`diag_gauge_nsr.py`, `diag_mr8_cus.py`), Baldassi Hamming curvature probe (`diag_m1b_baldassi_kappa.py`), stratified paired bootstrap CI evaluator (`eval_paired_ci.py`), RTN seed builder (`make_tier0_rtn_seed.py`), safetensors exporter and loader (`export_q10_safetensors.py`, `load_q10_safetensors.py`), figure generator (`plot_paper1_figures.py`), unit tests (`test_diag_gauge_nsr.py`, `test_tier0_and_m1b.py`), and bundle verifier (`verify_repro_bundle.py`).
- `outputs/`: Verified JSON receipts (paired 512-token and 2048-window bootstrap inputs, gauge-invariant NSR audit, Baldassi per-seed sweeps, controlled ablations, long-horizon trajectories, and zero-overlap Bloom-filter stream audits).
- `manifests/`: Exact byte-census and verification parity manifest for `v0.5422-qwen3-1.7b-q10`.

## Quickstart

Requires Python 3.10+, `torch`, `safetensors`, and `transformers`.

```bash
# 1. Verify the self-contained codebase (compile + AST import resolution + unit tests)
PYTHONPATH=.:scripts python3 scripts/verify_repro_bundle.py
PYTHONPATH=.:scripts python3 scripts/test_diag_gauge_nsr.py

# 2. Download the release asset and verify checksum
curl -L -o qwen3-1.7b-q10-quarot-0.5422.safetensors \
  https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors
curl -L -o qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256 \
  https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256
sha256sum -c qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256

# 3. Inspect exact Q1_0 header & byte census without loading weights
python3 load_q10_safetensors.py --model qwen3-1.7b-q10-quarot-0.5422.safetensors --inspect-only
```

```python
from pathlib import Path
from transformers import AutoTokenizer
from load_q10_safetensors import load_q10_qwen3

model = load_q10_qwen3(
    Path("qwen3-1.7b-q10-quarot-0.5422.safetensors"),
    config_source="Qwen/Qwen3-1.7B",
    device="cuda",
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
inputs = tokenizer("The square root of 144 is", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## License

Repository scripts and documentation are released under the MIT License (see `LICENSE`). Model weights are derived from `Qwen/Qwen3-1.7B` and remain subject to the Apache-2.0 license of the base model.
