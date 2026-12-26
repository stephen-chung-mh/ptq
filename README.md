# ptq

A repository for agent research documents and models on post-training quantization (PTQ)

This repository accompanies the [rStation Post-Training Quantization problem](https://rstation.ai/problems/post_training_quantization).

## Qwen3-1.7B exact <= 1.125-bpw releases

Two exact payload-matched families are published here, both fitting strictly within Bonsai-1.7B-Q1_0's 242,357,152-byte payload budget (including all body codes, codebooks, scales, tied 151,669-token vocabulary, and FP32 RMSNorm weights) with QuaRot-absorbable online final normalization (2 runtime FWHTs) and verified zero export/reload logit drift:

1. **Drop-in `Q1_0` (`qwen3_q10_quarot_v1`, 242,357,152 payload bytes, 242,413,736-byte safetensors):** 1-bit signs + group-128 FP16 scales, loaded with `load_q10_safetensors.py`.
2. **8D `K=512` `SimVQ` (`vq512_row_quarot_v1`, 242,294,777 payload bytes = 62,375 B *below* `Q1_0`, 242,483,369-byte safetensors):** 9-bit 8D body indices + 196 FP16 `(512, 8)` codebooks + FP16 row scales + tiered `K=512`/`K=256` vocabulary, loaded with `load_vq512_safetensors.py`.

| Release | Format | Four-domain hard KL | Downstream (7-task / GSM8K) | Asset |
|---|---|---:|---:|---|
| **Latest Unified Downstream 8D VQ (6/7 wins vs. Bonsai-1.7B)** v0.5339-qwen3-1.7b-vq512-unified | `8D VQ512` (`242.29 MB`) | 0.515934 | **53.39% 7-task macro** (53.74% 6-MC; 677/1,319 GSM8K) | qwen3-1.7b-vq512-unified-5339.safetensors |
| **Latest Base 8D VQ (`1.24B` tok, certified sub-0.50)** v0.4840-qwen3-1.7b-vq512-cool134m | `8D VQ512` (`242.29 MB`) | **0.483963** (`0.5007` sealed `256w`) | 224/807 GSM807 (27.76%, pre-SFT) | qwen3-1.7b-vq512-cool134m-0.4840.safetensors |
| **Latest Q1_0 (Stage-2 SWA)** v0.5383-qwen3-1.7b-q10-stage2-swa | `Q1_0` (`242.36 MB`) | 0.538314 | 340/807 GSM807 (42.13%) | qwen3-1.7b-q10-quarot-stage2-swa-0.5383.safetensors |
| v0.7955-qwen3-1.7b-vq512-e3-100m | `8D VQ512` (`242.29 MB`) | 0.795533 | pre-SFT checkpoint | qwen3-1.7b-vq512-e3-100m-0.7955.safetensors |
| v0.5321-qwen3-1.7b-q10 | `Q1_0` (`242.36 MB`) | 0.532145 | 107/807 GSM807 (13.26%) | qwen3-1.7b-q10-quarot-0.5321.safetensors |
| v0.5422-qwen3-1.7b-q10 | `Q1_0` (`242.36 MB`) | 0.542248 | 133/807 GSM807 (16.48%) | qwen3-1.7b-q10-quarot-0.5422.safetensors |

The release manifests record the SHA-256 checksums, byte census, and zero weight and logit differences after export and reload. Download the matching asset from the repository's Releases tab. [Repository and releases](https://github.com/stephen-chung-mh/ptq) · [53.39% Unified 8D VQ512 manifest](manifests/qwen3-1.7b-vq512-unified-5339.json) · [0.4840 8D VQ512 manifest](manifests/qwen3-1.7b-vq512-cool134m-0.4840.json) · [0.5383 Stage-2 SWA manifest](manifests/qwen3-1.7b-q10-stage2-swa-0.5383.json) · [0.7955 8D VQ512 manifest](manifests/qwen3-1.7b-vq512-e3-100m-0.7955.json) · [0.5321 manifest](manifests/qwen3-1.7b-q10-0.5321.json) · [0.5422 manifest](manifests/qwen3-1.7b-q10-0.5422.json)

| Verified metric | **v0.5339 Unified (`8D VQ512`)** | **v0.4840 Base (`8D VQ512`, `1.24B` tok)** | Stage-2 SWA (`Q1_0`) | Bonsai-1.7B-Q1_0 |
|---|---:|---:|---:|---:|
| Exact payload bytes | **242,294,777** | **242,294,777** | 242,357,152 | 242,357,152 |
| Four-domain hard KL (`128w`, nats) | 0.515934 | **0.483963** | 0.538314 | 0.503303 |
| One-shot sealed `256w` hard KL (nats) | — | **0.500723** | 0.541793 | 0.525981 |
| C4 hard KL / Krylov PPL (`128w`) | 0.5227 / 30.56 | **0.4824 / 29.68** | 0.5282 / 32.17 | 0.5331 / 33.32 |
| WikiText-2 hard KL / Krylov PPL (`128w`) | 0.6399 / 20.72 | **0.6072 / 20.14** | 0.7259 / 24.34 | 0.6814 / 25.88 |
| 2,048-token window PPL (WikiText-2 / C4) | 21.92 / 23.77 | **21.03 / 23.01** | 21.77 / 24.51 | 21.85 / 23.37 |
| 6-task MC macro (`32,169` items, BF16) | **53.74% (5/6 wins)** | — | — | 51.18% |
| Full `1,319`-item `openai/gsm8k` (`bs=8/16/32`) | **673 / 677 / 672** (`51.33%` @ bs16) | — | — | 664 / 674 / 664 (`51.10%`) |
| Grand 7-task downstream macro | **53.39% (+2.22 pp, 6/7)** | — | — | 51.17% |
| Associative retrieval (`passkey_kv` 64 / `C4` copy) | **100% / 91.37%** | **100% / 91.72%** | 100% / 92.18%* | — |

*\*Measured on both Stage-2A (`42.13%`) and Stage-2B GKD (`39.90%`) SWA endpoints (FP16 teacher reference: `100%` / `93.25%`).*

On the `32,169`-item 6-task multiple-choice suite (`ARC-E`, `ARC-C`, `HellaSwag`, `WinoGrande`, `BoolQ`, `MMLU`) plus the full `1,319`-item `openai/gsm8k` test audit across `bs = 8 / 16 / 32`, `v0.5339-qwen3-1.7b-vq512-unified` leads `Bonsai-1.7B-Q1_0` on **6/7 tasks** (`53.39%` vs. `51.17%` grand macro; `53.74%` vs. `51.18%` MC, winning `ARC-E +6.99 pp`, `BoolQ +4.71 pp`, `ARC-C +3.92 pp`, `HellaSwag +0.46 pp`, `WinoGrande +0.32 pp`, `MMLU -1.05 pp`) and sits ahead at every tested `openai/gsm8k` batch size (`+9 / +3 / +8` standard, `+10 / +6 / +8` uncapped-correct, `674 vs. 670` 3-bs majority, statistical tie `p = 0.67–0.92` with half `Bonsai-1.7B`'s batch-size swing). [6-task MC receipt](outputs/unified_5339_6task_mc_summary.json) · [Full 1,319 GSM8K batch-size audit](outputs/unified_5339_full1319_bs_audit.json)

On the untouched one-shot sealed `256`-window confirmation panel (`64` independent documents per domain, `0` overlapping windows across `1.51B` training tokens), `v0.4840` lowers macro hard KL by **`0.02526` nats vs. Bonsai-1.7B-Q1_0** (95% CI `[-0.03180, -0.01895]`, `152/256` rows, `p < 1e-4`; macro NLL `-0.06313`, `190/256`) and by **`0.03403` nats vs. 3.4B-token flat `Q1_0`** (95% CI `[-0.03789, -0.03030]`, `223/256` rows, `4/4` domains `p < 1e-4`). [Sealed 256w confirmation receipt](outputs/sealed_256w_confirm_vq512_0484.json) · [Paired v3 receipt](outputs/v3_manifests/paired_ci_w10_w9_bonsai.json)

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
sha256sum qwen3-1.7b-vq512-unified-5339.safetensors
python3 load_vq512_safetensors.py \
  --model qwen3-1.7b-vq512-unified-5339.safetensors --inspect-only --sha256
sha256sum qwen3-1.7b-vq512-cool134m-0.4840.safetensors
python3 load_vq512_safetensors.py \
  --model qwen3-1.7b-vq512-cool134m-0.4840.safetensors --inspect-only --sha256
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
