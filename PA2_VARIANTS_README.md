# PA2 Quick Draw — Variant Notebooks

**Baseline (do not modify):** `25280019_PA2.ipynb` — current best Champion (MLPResidual 896→640→448→256→128, OneCycleLR, mixup 0.15, noise 0.04, dropout 0.38). Use this as the reference when comparing.

**Best combination (run after analysis):** `PA2_best_combo.ipynb` — applies **SiLU + dropout 0.42** (top two single-strategy gains). Use this for your best single-run submission after confirming results.

**Variant notebooks:** Each new notebook copies the baseline and changes **one approach** so you can run them in parallel and compare Best Val Accuracy (and optionally test-set performance) to pick the best.

---

## Scope: 9 variant notebooks

| # | Notebook | What it implements |
|---|----------|--------------------|
| 1 | **PA2_v2_stronger_aug.ipynb** | Stronger augmentation: `noise_std=0.055`, `mixup_alpha=0.2`, plus **random erasing** (zero 12% of 784 input dimensions at random during training). Same Champion architecture and schedule. |
| 2 | **PA2_v3_full3m.ipynb** | Champion uses **full ~3M parameter budget**: larger MLPResidual `[960, 704, 512, 320, 128]` (~2.9M params). Same training (OneCycleLR, dropout, mixup, etc.). |
| 3 | **PA2_v4_layernorm.ipynb** | Champion MLPResidual with **LayerNorm** instead of BatchNorm in all residual blocks. Same architecture and training hyperparameters. |
| 4 | **PA2_v5_silu.ipynb** | Champion with **SiLU (Swish)** activation instead of GELU. Same architecture and training. |
| 5 | **PA2_v6_onecycle_tuned.ipynb** | **OneCycleLR tuned:** `onecycle_peak_lr=4e-3`, `onecycle_pct_warmup=0.3` (was 3e-3 and 0.25). Same Champion architecture and other settings. |
| 6 | **PA2_v7_dropout035.ipynb** | Champion **dropout=0.35** (slightly lower than baseline 0.38). Rest unchanged. |
| 7 | **PA2_v8_dropout042.ipynb** | Champion **dropout=0.42** (slightly higher). Rest unchanged. |
| 8 | **PA2_v9_batch256.ipynb** | **Batch size 256** for all training (Pancake, Tower, Champion). Same Champion architecture and hyperparameters. |
| 9 | **PA2_v10_mixup_second_half.ipynb** | **Mixup only in second half of training:** mixup_alpha=0.15 from epoch 21 to 40; epochs 1–20 no mixup. Same Champion otherwise. |

---

## How to compare

1. Run **25280019_PA2.ipynb** (baseline) and note **Champion Best Val Accuracy** and param count.
2. Run each variant notebook (e.g. in separate kernels or one after another). Note **Champion Best Val Accuracy** from each.
3. Optionally run the inference cell in the best variant(s) and submit to the leaderboard to compare test score.
4. Pick the variant with the **highest Champion Best Val Accuracy** (and/or best leaderboard score) for your final report/submission.

---

## Results analysis (after running all variants)

Champion **Best Val Accuracy** from each run (third experiment = Champion):

| Rank | Notebook | Strategy | Champion Best Val Acc |
|------|----------|----------|------------------------|
| 1 | **PA2_v5_silu.ipynb** | SiLU activation | **80.07%** |
| 2 | PA2_v8_dropout042.ipynb | Dropout 0.42 | 79.57% |
| 3 | PA2_v4_layernorm.ipynb | LayerNorm (no BatchNorm) | 79.48% |
| 4 | PA2_v10_mixup_second_half.ipynb | Mixup from epoch 21 only | 79.42% |
| 5 | PA2_v3_full3m.ipynb | ~2.9M params (full budget) | 79.32% |
| 6 | PA2_v9_batch256.ipynb | Batch size 256 | 79.25% |
| 7 | 25280019_PA2.ipynb (baseline) | — | 79.07% |
| 7 | PA2_v7_dropout035.ipynb | Dropout 0.35 | 79.07% |
| 9 | PA2_v6_onecycle_tuned.ipynb | OneCycle peak 4e-3, warmup 0.3 | 78.85% |
| 10 | PA2_v2_stronger_aug.ipynb | Stronger aug + random erase | 78.43% |

**Findings:**

- **Best single change:** **SiLU (Swish)** activation gives the largest gain (+1.00 pp over baseline).
- **Second:** **Dropout 0.42** (+0.50 pp) improves over baseline 0.38; dropout 0.35 ties baseline.
- **LayerNorm** and **mixup second half** also beat baseline; **stronger augmentation** and **tuned OneCycle** hurt slightly.
- **Recommended combination:** Use **SiLU + dropout 0.42** together (both apply only to the Champion model and do not conflict). See **PA2_best_combo.ipynb** for a single notebook that applies this combination. Run it to see if the two strategies stack for even higher val accuracy.

---

## Constraints (all notebooks)

- MLP only (no CNNs).
- Champion ≤ 3M parameters, ≤ 40 epochs.
- Tower: no residual/skip connections.
- Same data: 90/10 split, same `processed_data` paths.
