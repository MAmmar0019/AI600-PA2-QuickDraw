# PA2 Quick Draw — Steps From the Start

This document explains **all the steps we took** to improve the PA2 Quick Draw 15-class MLP classifier, from the baseline notebook to the final best combination.

---

## Step 1: Establish the baseline

- **Notebook:** `25280019_PA2.ipynb` (left unchanged as the reference).
- **Task:** Quick Draw 15-class classification, **MLP only**, with constraints:
  - Champion model ≤ 3M parameters, ≤ 40 epochs.
  - Same data: 90/10 train/val split (e.g. ~54k train / ~6k val).
- **Champion setup:**
  - **Architecture:** MLPResidual with hidden sizes `[896, 640, 448, 256, 128]` (~2.44M params).
  - **Activation:** GELU.
  - **Normalization:** BatchNorm in residual blocks.
  - **Training:** OneCycleLR (peak 3e-3, warmup 25%), mixup 0.15, input noise 0.04, label smoothing 0.08, weight decay 1.2e-3, gradient clipping 1.0.
  - **Regularization:** Dropout 0.38.
- **Baseline result:** Champion **Best Val Accuracy ≈ 79.07%**.

---

## Step 2: Decide what to vary

We wanted to see which **single** changes help most, so we chose one strategy per variant:

| # | Strategy | Rationale |
|---|----------|-----------|
| 1 | Stronger augmentation | More noise, higher mixup, random erasing — might improve generalization. |
| 2 | Full ~3M params | Use the full parameter budget for more capacity. |
| 3 | LayerNorm instead of BatchNorm | Different normalization can behave better with small batches or residual MLPs. |
| 4 | SiLU (Swish) instead of GELU | Smooth activation often helps optimization. |
| 5 | OneCycleLR tuned | Slightly higher peak LR and longer warmup. |
| 6 | Dropout 0.35 | Slightly less regularization. |
| 7 | Dropout 0.42 | Slightly more regularization. |
| 8 | Batch size 256 | Larger batches for more stable gradients. |
| 9 | Mixup only in second half | Let the model train without mixup early, then regularize later. |

---

## Step 3: Create the variant notebooks

We created **9 variant notebooks**, each a copy of the baseline with **exactly one** of the above changes applied to the Champion (or to global settings where relevant):

| Notebook | Change |
|----------|--------|
| **PA2_v2_stronger_aug.ipynb** | `noise_std=0.055`, `mixup_alpha=0.2`, random erasing (zero 12% of 784 dims). |
| **PA2_v3_full3m.ipynb** | Champion: MLPResidual `[960, 704, 512, 320, 128]` (~2.9M params). |
| **PA2_v4_layernorm.ipynb** | Champion: LayerNorm instead of BatchNorm in residual blocks. |
| **PA2_v5_silu.ipynb** | Champion: SiLU activation instead of GELU. |
| **PA2_v6_onecycle_tuned.ipynb** | OneCycleLR: peak 4e-3, warmup 30%. |
| **PA2_v7_dropout035.ipynb** | Champion: `dropout=0.35`. |
| **PA2_v8_dropout042.ipynb** | Champion: `dropout=0.42`. |
| **PA2_v9_batch256.ipynb** | Global `BATCH_SIZE=256` for all experiments. |
| **PA2_v10_mixup_second_half.ipynb** | Mixup only from epoch 21 to 40; no mixup in epochs 1–20. |

Pancake and Tower experiments were kept the same (or minimally affected, e.g. by batch size) so that **Champion Best Val Accuracy** could be compared fairly.

---

## Step 4: Document the variants

We added **PA2_VARIANTS_README.md** to describe:

- Which notebook is the baseline and which is the “best combination” (created later).
- What each variant tests (the table above).
- How to compare: run baseline and each variant, record Champion Best Val Accuracy (and optionally test/leaderboard score).
- Assignment constraints (MLP only, ≤3M params, ≤40 epochs, etc.).

---

## Step 5: Run all variants

All notebooks were run (baseline + 9 variants). For each run we recorded:

- **Champion Best Val Accuracy** (main metric).
- Param count (all under 3M).
- Optionally: final train/val acc from the comparison table.

---

## Step 6: Analyze results and rank strategies

We compared **Champion Best Val Accuracy** across all runs and ranked them:

| Rank | Notebook | Strategy | Champion Best Val Acc |
|------|----------|----------|------------------------|
| 1 | **PA2_v5_silu.ipynb** | SiLU activation | **80.07%** |
| 2 | PA2_v8_dropout042.ipynb | Dropout 0.42 | 79.57% |
| 3 | PA2_v4_layernorm.ipynb | LayerNorm | 79.48% |
| 4 | PA2_v10_mixup_second_half.ipynb | Mixup from epoch 21 | 79.42% |
| 5 | PA2_v3_full3m.ipynb | ~2.9M params | 79.32% |
| 6 | PA2_v9_batch256.ipynb | Batch size 256 | 79.25% |
| 7 | 25280019_PA2.ipynb (baseline) | — | 79.07% |
| 7 | PA2_v7_dropout035.ipynb | Dropout 0.35 | 79.07% |
| 9 | PA2_v6_onecycle_tuned.ipynb | OneCycle tuned | 78.85% |
| 10 | PA2_v2_stronger_aug.ipynb | Stronger aug + random erase | 78.43% |

**Findings:**

- **Best single change:** SiLU gave the largest gain (+1.00 pp over baseline).
- **Second best:** Dropout 0.42 (+0.50 pp).
- LayerNorm and “mixup second half” also beat baseline.
- Stronger augmentation and tuned OneCycle were slightly worse than baseline.

---

## Step 7: Choose a best combination and create one notebook

We combined the **top two single-strategy improvements** that do not conflict:

- **SiLU** activation (from v5).
- **Dropout 0.42** (from v8).

Both apply only to the Champion model; no other hyperparameters were changed.

- **Notebook created:** **PA2_best_combo.ipynb**
  - Same as PA2_v5_silu (Champion with SiLU) but with **dropout=0.42** instead of 0.38.
- **Purpose:** Run this once to see if SiLU + dropout 0.42 together beat the best single variant (v5 at 80.07%) and use it for the best single-run submission.

The results analysis and pointer to this combo were also added to **PA2_VARIANTS_README.md**.

---

## Summary: what exists now

| Item | Description |
|------|-------------|
| **25280019_PA2.ipynb** | Baseline (unchanged). Champion ≈ 79.07% val. |
| **PA2_v2 … v10** | 9 variant notebooks, one strategy each. |
| **PA2_best_combo.ipynb** | Best combination: SiLU + dropout 0.42. Run to evaluate combined gain. |
| **PA2_VARIANTS_README.md** | Variant scope, how to compare, results table, constraints. |
| **PA2_STEPS_README.md** | This file — all steps from the start. |

---

## Constraints (all notebooks)

- MLP only (no CNNs).
- Champion ≤ 3M parameters, ≤ 40 epochs.
- Tower: no residual/skip connections.
- Same data and 90/10 split, same `processed_data` paths.
