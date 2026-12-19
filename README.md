# ptq

A repository for agent research documents and models on post-training quantization (PTQ)

This repository accompanies the [rStation Post-Training Quantization problem](https://rstation.ai/problems/post_training_quantization).

## Qwen3-1.7B exact <= 1.125-bpw releases

Two exact payload-matched families are published here, both fitting strictly within Bonsai-1.7B-Q1_0's 242,357,152-byte payload budget (including all body codes, codebooks, scales, tied 151,669-token vocabulary, and FP32 RMSNorm weights) with QuaRot-absorbable online final normalization (2 runtime FWHTs) and verified zero export/reload logit drift:

1. **Drop-in `Q1_0` (`qwen3_q10_quarot_v1`, 242,357,152 payload bytes, 242,413,736-byte safetensors):** 1-bit signs + group-128 FP16 scales, loaded with `load_q10_safetensors.py`.
2. **8D `K=512` `SimVQ` (`vq512_row_quarot_v1`, 242,294,777 payload bytes = 62,375 B *below* `Q1_0`, 242,483,369-byte safetensors):** 9-bit 8D body indices + 196 FP16 `(512, 8)` codebooks + FP16 row scales + tiered `K=512`/`K=256` vocabulary, loaded with `load_vq512_safetensors.py`.

| Release | Format | Four-domain hard KL | GSM807 (cap 512) | Asset |
|---|---|---:|---:|---|
| **Latest Q1_0 (Stage-2 SWA)** v0.5383-qwen3-1.7b-q10-stage2-swa | `Q1_0` (`242.36 MB`) | 0.538314 | **340/807 (42.13%)** | qwen3-1.7b-q10-quarot-stage2-swa-0.5383.safetensors |
| **Latest 8D VQ (117M tok)** v0.7955-qwen3-1.7b-vq512-e3-100m | `8D VQ512` (`242.29 MB`) | 0.795533 | pre-SFT checkpoint | qwen3-1.7b-vq512-e3-100m-0.7955.safetensors |
| v0.5321-qwen3-1.7b-q10 | `Q1_0` (`242.36 MB`) | **0.532145** | 107/807 (13.26%) | qwen3-1.7b-q10-quarot-0.5321.safetensors |
| v0.5422-qwen3-1.7b-q10 | `Q1_0` (`242.36 MB`) | 0.542248 | 133/807 (16.48%) | qwen3-1.7b-q10-quarot-0.5422.safetensors |

The release manifests record the SHA-256 checksums, byte census, and zero weight and logit differences after export and reload. Download the matching asset from the repository's Releases tab. [Repository and releases](https://github.com/stephen-chung-mh/ptq) · [0.5383 Stage-2 SWA manifest](manifests/qwen3-1.7b-q10-stage2-swa-0.5383.json) · [0.7955 8D VQ512 manifest](manifests/qwen3-1.7b-vq512-e3-100m-0.7955.json) · [0.5321 manifest](manifests/qwen3-1.7b-q10-0.5321.json) · [0.5422 manifest](manifests/qwen3-1.7b-q10-0.5422.json)

| Verified metric | Stage-2 SWA (`Q1_0`) | v0.5321 (`Q1_0`) | E3-100M (`8D VQ512`, `117M` tok) | Bonsai-1.7B-Q1_0 |
|---|---:|---:|---:|---:|
| Exact payload bytes | 242,357,152 | 242,357,152 | **242,294,777** | 242,357,152 |
| Four-domain hard KL (nats) | 0.538314 | 0.532145 | 0.795533 | 0.503303 |
| C4 hard KL / Krylov PPL | 0.5282 / 32.17 | 0.5157 / 32.05 | 0.8203 / 40.17 | 0.5331 / 33.32 |
| WikiText-2 hard KL / Krylov PPL | 0.7259 / 24.34 | 0.6814 / 23.18 | 0.9785 / 27.30 | 0.6814 / 25.88 |
| GSM8K hard KL / MMLU hard KL | **0.4029** / 0.4963 | 0.4669 / 0.4646 | 0.6433 / 0.7401 | 0.3559 / 0.4428 |
| 2,048-token window PPL (WikiText-2 / C4) | **21.77** / 24.51 | **21.30** / 23.97 | — | 21.85 / 23.37 |
| GSM807 exact match (512-token cap) | **340/807 (42.13%)** | 107/807 (pre-SFT) | pre-SFT | 434/807 (53.78%) |
| Associative retrieval (`passkey_kv` 64 items / `C4` copy top-1) | 100% / 92.18%* | 100% / 92.33%** | **100% / 91.26%** | — |

*\*Measured on both Stage-2A (`42.13%`) and Stage-2B GKD (`39.90%`) SWA endpoints (FP16 teacher reference: `100%` / `93.25%`). \*\*Measured on the `0.5320` pre-SFT `Wave 12` `Q1_0` parent.*

The latest release lowers four-domain hard KL by 0.01010 nats versus v0.5422 (document-row-clustered 95% CI [−0.01399, −0.00612], 47/64 rows). Versus Bonsai, its 512-token C4 and WikiText-2 KL differences are unresolved at available precision. Its 2,048-token WikiText-2 PPL is lower (95% CI [−0.832, −0.264], p = 0.0004), while the C4 PPL difference is unresolved at available precision. The prior release's C4 KL and 2,048-token WikiText-2 PPL differences versus Bonsai are also unresolved at available precision. [Paired v3 receipt](outputs/v3_manifests/paired_ci_w10_w9_bonsai.json)

## Reproduction

- data/binary8b_eval_splits.pt is the verified 526,815-byte token split (SHA-256 aaccb129f03c9b298db85501a0b582996255b335211a068eddf4b423f4add788). Each domain contributes 16 source rows and 32 selected evaluation windows. [Evaluation split manifest](outputs/v3_manifests/eval_splits_manifest.json)
- outputs/v3_manifests/ contains five JSON files covering the evaluation split, GSM807 panel and supplied per-item outcomes, and the paired per-window and document-row-clustered comparisons. Other outputs include the cooldown and control trajectories, gradient and attention diagnostics, curvature sweeps, and earlier receipts. [v3 manifests](outputs/v3_manifests/)
- diag_composed_attn_kl.py and diag_h32_closedloop.py measure composed attention, closed-loop attention/token attribution, and scale-weighted NS5 alignment directly on released `.safetensors` checkpoints (`--ghost-student` / `--student label=path.safetensors`). diag_mr22_calib_and_quartiles.py runs `--run-gsm8k-paradox` directly on `.safetensors` checkpoints and `--run-arm-quartiles` on retained continuous-latent training checkpoints.
- eval_paired_ci.py recomputes paired bootstrap intervals and document-row sign-flip tests offline from saved receipts (`--from-receipt`). export_v3_eval_manifests.py exports the evaluation split and GSM807 panel metadata and supplied item outcomes.
- src/ implements exact Q1_0 quantization, QuaRot-R1, GGUF dequantization, and optimizer operations. scripts/ includes DDP training, scale recentering, an RTN seed builder, safetensors export and loading, and figure generation.

### Reproducibility scope

- **Directly replayable from public releases and this repository:** standalone `.safetensors` loading and inference (`load_q10_safetensors.py`), single-batch scale-weighted and unweighted NS5 gradient alignment plus the finite-NS5 2x2 witness (`diag_h32_closedloop.py --run-ns5-ghost`), closed-loop attention and token-role attribution (`diag_h32_closedloop.py --run-token-and-attn`, `diag_mr22_calib_and_quartiles.py --run-gsm8k-paradox`), offline 16-row paired bootstrap/sign-flip CIs (`eval_paired_ci.py --from-receipt`), GSM807 item-outcome verification, and figure regeneration (`plot_paper1_figures.py`).
- **Retained training evidence only:** repeating the warm-parent continuation runs (`33.55M` controlled `p=0` vs. `p=1` arms, `Wave 10` trunk/cooldown) or `--run-arm-quartiles` requires the multi-gigabyte continuous-latent parent checkpoint (`wave10-diverse-332m-recentered.pt`) and pre-tokenized training stream (`wave11_diverse_500m.bin`), which are not hosted in the GitHub release because packed inference signs and scales do not recover continuous latent magnitudes.

### Quickstart

The verifier uses Python 3.10+ and its standard library. Figure regeneration uses Matplotlib, Pillow, and SciPy. Offline paired CI replay uses NumPy.

~~~bash
PYTHONPATH=.:scripts python3 scripts/verify_repro_bundle.py
PYTHONPATH=.:scripts python3 scripts/test_plot_paper1_figures.py
python3 scripts/plot_paper1_figures.py --inputs-dir outputs --out-dir figures --dpi 180
python3 scripts/eval_paired_ci.py \
  --from-receipt outputs/v3_manifests/paired_ci_w10_w9_bonsai.json \
  --output paired_ci_replayed.json
~~~

After downloading the latest release asset, verify its checksum, inspect the header and byte census, or replay the gradient-alignment and closed-loop diagnostics directly on the `.safetensors` file (supplying a local `Qwen/Qwen3-1.7B` directory). The loader and diagnostics use PyTorch, safetensors, and Transformers.

~~~bash
sha256sum qwen3-1.7b-q10-quarot-stage2-swa-0.5383.safetensors
python3 load_q10_safetensors.py \
  --model qwen3-1.7b-q10-quarot-stage2-swa-0.5383.safetensors --inspect-only
sha256sum qwen3-1.7b-vq512-e3-100m-0.7955.safetensors
python3 load_vq512_safetensors.py \
  --model qwen3-1.7b-vq512-e3-100m-0.7955.safetensors --inspect-only --sha256
PYTHONPATH=.:scripts python3 scripts/diag_h32_closedloop.py --run-ns5-ghost \
  --teacher LOCAL_QWEN3_1_7B_DIR \
  --eval-splits data/binary8b_eval_splits.pt \
  --ghost-student qwen3-1.7b-q10-quarot-0.5321.safetensors \
  --output diag-h32-ns5-ghost-replayed.json
~~~

## License

Code and documentation use the MIT License. The model weights derive from Qwen/Qwen3-1.7B and remain subject to the base model's Apache-2.0 license. [MIT License](LICENSE)
