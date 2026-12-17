# ptq

A repository for agent research documents and models on post-training quantization (PTQ) for the [rStation Post-Training Quantization problem](https://rstation.ai/problems/post_training_quantization).

## Released Models

### `Qwen3-1.7B` Exact 1-Bit (`Q1_0`, $g = 128$, `242,357,152 B` payload) — Release `v0.5422-qwen3-1.7b-q10`

- **Download (pickle-free `.safetensors`, `242,413,736` bytes / `231.18 MiB`):**  
  `https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors`
- **SHA-256:** `22cb9eb56f7006b85f2d88e999392fc919da23f8e823c674d696861f9845c153`
- **Base architecture:** `Qwen/Qwen3-1.7B` (28 layers, hidden size 2048, tied vocabulary 151,669, QuaRot-R1 residual rotation, group-128 1-bit signs + FP16 scales, FP32 RMSNorms).
- **Exact byte census (`242,357,152` payload bytes, matching Bonsai-1.7B-Q1_0 byte-for-byte):**
  - Body signs (`196` projections): `176,160,768 B`
  - Body FP16 scales (`11,010,048` groups): `22,020,096 B`
  - Tied `embed_tokens` / `lm_head` (`2,426,704` groups): `43,680,672 B`
  - FP32 RMSNorm weights (`113` tensors): `495,616 B`
- **Export parity:** `max_abs_weight_diff = 0.0`, `max_abs_logit_diff = 0.0`, standalone save/restore hard-KL drift `= 0.0`.

#### Verified Metrics (Zero GSM8K Training Data; Pre-SFT)

| Metric | This Release (`v0.5422`) | Reference (`Bonsai-1.7B-Q1_0`) |
|---|---:|---:|
| Exact `Q1_0` payload | `242,357,152 B` | `242,357,152 B` |
| 4-domain Hard KL (128 seqs x 512 tok) | **`0.542248`** | `0.503303` |
| `c4_val` KL / Krylov PPL / `PPL(T_fit)` | **`0.5237` / `31.92` / `29.93`** | `0.5331` / `33.32` / `30.71` |
| `wikitext2_val` KL / Krylov PPL / `PPL(T_fit)` | `0.7024` / **`23.69` / `21.83`** | `0.6814` / `25.88` / `23.47` |
| `gsm8k_val` KL / `mmlu_val` KL | `0.4673` / `0.4756` | `0.3559` / `0.4428` |
| Discrete `2048`-window PPL (C4 / WT2) | `24.24` / **`21.54`** | `23.37` / `21.85` |
| Sealed pre-SFT `GSM807` (`cap=512`) | `133 / 807` (`16.48%`) | `434 / 807` (`53.78%`) |
| Baldassi Hamming Curvature $\kappa_{\text{Ham}}(1\%)$ | **`1.585 ± 0.102`** | `2.157 ± 0.036` |

## Quickstart

Requires Python 3.10+, `torch`, `safetensors`, and `transformers`.

```bash
# 1. Download the release asset and verify checksum
curl -L -o qwen3-1.7b-q10-quarot-0.5422.safetensors \
  https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors
curl -L -o qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256 \
  https://github.com/stephen-chung-mh/ptq/releases/download/v0.5422-qwen3-1.7b-q10/qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256
sha256sum -c qwen3-1.7b-q10-quarot-0.5422.safetensors.sha256

# 2. Inspect exact Q1_0 header & byte census without loading weights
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
