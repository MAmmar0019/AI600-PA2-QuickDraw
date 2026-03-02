# PA2 Quick Draw — Report Draft (Text)

This file contains the narrative answers for the PA2 report.
You will later copy/paste these into your LaTeX template.

---

## 1. Problem Setup and Dataset

The assignment uses a 15-class subset of the **Quick, Draw!** doodle dataset. Each example is a 28×28 grayscale sketch drawn by a human in under 20 seconds, flattened to a 784-dimensional vector.

- **Input:** 28×28 grayscale bitmaps, flattened to 784 features and normalized to [0, 1].  
- **Labels:** 15 object categories (e.g., apple, cookie, donut, pizza, rabbit, t-shirt, wheel, etc.).  
- **Split:** We load the provided `quickdraw_train.npz` and split it into **90% train / 10% validation** (roughly 54k / 6k samples) using `random_split`. The hidden test set `quickdraw_test.npz` is used only for leaderboard submissions.

Constraints from the PDF:

- Only **MLPs** are allowed (no CNNs).  
- Champion model must have **≤ 3M parameters** and be trained for **≤ 40 epochs**.  
- Test leaderboard also rewards **efficiency** (fewer parameters / fewer epochs) in addition to test accuracy.

All of our models follow these constraints. We flatten images, normalize them, and then feed them into fully-connected networks.

---

## 2. Part A – Pancake (Wide Shallow Network)

### 2.1 Architecture

For Part A, the goal was to test the hypothesis that “raw memorization power” (a very wide layer) might be enough for Quick, Draw!.

We implemented a **Pancake MLP** using the shared `MLP` class:

- **Hidden layers:** 1 wide hidden layer (effectively a “pancake”).  
- **Example configuration:**  
  - Input: 784  
  - Hidden: 2048 neurons  
  - Output: 15 classes  
- **Activation:** GELU (via `MLP`’s `activation='gelu'`).  
- **Regularization:**  
  - Dropout (moderate rate), applied after the hidden layer.  
  - Weight decay via AdamW.  
- **BatchNorm:** Used in the hidden layer.

This gives a model with roughly **1.6M parameters**, comfortably under the 3M limit.

### 2.2 Training setup

Across all models we tried to keep training settings as consistent as possible:

- **Optimizer:** AdamW with base learning rate `1e-3`.  
- **Scheduler:** OneCycleLR for 40 epochs, with peak LR `3e-3` and cosine annealing.  
- **Augmentation and regularization in training:**
  - **Mixup:** `mixup_alpha=0.15`.  
  - **Input Gaussian noise:** `noise_std=0.04`.  
  - **Label smoothing:** `label_smoothing=0.08`.  
  - **Gradient clipping:** `max_grad_norm=1.0`.

These are implemented inside the shared `run_experiment` and `train_one_epoch` functions.

### 2.3 Results for Part A

On the 90/10 train/validation split:

- **Pancake Best Val Accuracy:** around **76–77%** (values of ≈0.76–0.77 depending on the exact run).  
- **Training accuracy:** noticeably higher than validation (clear overfitting trend).

The Pancake model does learn a useful decision boundary and reaches decent accuracy, but it **overfits more** than deeper architectures with similar or even fewer parameters. This suggests that a single very wide layer is not the most effective way to use our parameter budget on this task.

---

## 3. Part B – Tower (Deep Narrow Network)

### 3.1 Architecture

For Part B, we focused on **depth** over width:

- **Hidden layers:** 5+ narrow layers (e.g., 6 layers of 256 units).  
- **Example configuration:**  
  - Input: 784  
  - Hidden: `[256, 256, 256, 256, 256, 256]`  
  - Output: 15  
- **Activation:** GELU.  
- **Regularization:**  
  - Dropout applied after each hidden layer.  
  - **BatchNorm** on each hidden layer (as encouraged by the assignment for deep nets with no residuals).
- **Parameters:** around **0.5–0.6M**, significantly smaller than the Pancake.

The idea was to see if a deeper, more hierarchical representation with fewer parameters can match or beat the wide shallow model.

### 3.2 Training setup

We used the same training harness:

- AdamW + OneCycleLR for 40 epochs.  
- Mixup (0.15), noise (0.04), label smoothing (0.08).  
- Gradient clipping.

### 3.3 Results for Part B

On the same 90/10 split:

- **Tower Best Val Accuracy:** around **75.5–76.5%**.  
- **Training accuracy:** similar or slightly lower than Pancake, but with a **smaller gap** between train and validation.

Even though the Tower has **fewer parameters** than the Pancake, its validation accuracy is **in the same ballpark**. This supports the idea that deeper networks can be more parameter‑efficient: they can reach similar expressiveness with fewer parameters by building a hierarchy of features.

Still, both Pancake and Tower fall short of our best Champion model.

---

## 4. Part C – Champion (Final Leaderboard Model)

### 4.1 Champion architecture (best_combo)

The Champion is an **MLPResidual** network that combines depth, width, and residual connections:

- **Base architecture:** `MLPResidual` with residual blocks every two layers.  
- **Hidden sizes:** `[896, 640, 448, 256, 128]`.  
- **Output:** 15 classes.  
- **Activation:** **SiLU (Swish)** – chosen after experiments showed it beats GELU for this architecture.  
- **Normalization:** BatchNorm in each linear sub‑layer within the residual blocks.  
- **Dropout:** **0.42** applied after activations inside each block.  
- **Parameters:** ~**2.44M**, under the 3M limit.

Each residual block takes the input, applies two linear+BatchNorm+activation steps with dropout, and adds a projected skip connection. This improves gradient flow and stabilizes training, especially with depth and strong augmentations.

### 4.2 Training configuration

For the Champion we settled on:

- **Epochs:** 40 (maximum allowed).  
- **Optimizer:** AdamW with `lr=1e-3`, `weight_decay=1.2e-3`.  
- **Scheduler:** OneCycleLR:  
  - Peak LR: `3e-3`  
  - `pct_start = 0.25` (25% warmup)  
  - Cosine anneal afterwards.  
- **Regularization and augmentation:**
  - **Dropout:** 0.42.  
  - **Mixup:** `mixup_alpha=0.15`.  
  - **Input noise:** `noise_std=0.04`.  
  - **Label smoothing:** `label_smoothing=0.08`.  
  - **Gradient clipping:** `max_grad_norm=1.0`.

All of these are implemented in `run_experiment` and `train_one_epoch`. Validation selection is done via the **best validation accuracy** during training, not just the final epoch; we reload the best checkpoint at the end.

### 4.3 Champion results

On the 90/10 split:

- **Champion Best Val Accuracy (best_combo):** about **80.3%** (0.8030).  
- Training accuracy reaches the **low 90s**, but the validation accuracy peaks around 80–81%, indicating some overfitting but much less than a naively trained wide MLP without regularization.

This is a **significant improvement** over both Pancake and Tower:

- +3–4 points over Pancake/Tower on validation accuracy.  
- Better parameter efficiency than a hypothetical full 3M‑parameter model without residuals or careful regularization.

We also trained a full‑train version (`PA2_best_combo_fulltrain`) where we used **all labeled training examples (no 90/10 split)** and then ran inference on the hidden test set. That model is what we used for leaderboard submissions.

---

## 5. Experiments with Variants (what we tried and learned)

Before settling on the final Champion configuration, we ran a series of controlled experiments where **each variant changed only one thing** relative to the baseline Champion.

Key findings:

- **Activation function:** SiLU vs GELU  
  SiLU consistently gave **~+1 percentage point** val accuracy over GELU for this Champion architecture.

- **Dropout rate:** 0.35, 0.38, 0.42  
  0.42 gave the best validation accuracy; 0.35 and 0.38 were slightly worse or equal to baseline.

- **Batch size:** 128 vs 256  
  Batch size 256 was comparable but not clearly better; we kept 128 as a stable default.

- **OneCycleLR schedule:**  
  A more aggressive schedule (higher peak LR and longer warmup) slightly **hurt** validation accuracy, so we reverted to the original.

- **Stronger augmentation:**  
  Increased mixup (`mixup_alpha=0.2`), stronger noise (`noise_std=0.055`) and aggressive random erasing (zeroing 12% of input dims) **reduced** validation accuracy; it appears too aggressive.

- **Label smoothing and weight decay sweeps:**  
  `label_smoothing=0.10` hurt performance vs 0.08; `weight_decay=8e‑4` (lower) also hurt. We stayed at `label_smoothing=0.08` and `weight_decay=1.2e‑3`.

---

## 6. Part D – Theoretical Analysis

### 6.1 Width vs Depth (Pancake vs Tower vs Champion)

**Parameter counts (approximate):**

- **Pancake (Part A):** very wide single hidden layer (e.g., 784→2048→15), ~1.6M parameters.  
- **Tower (Part B):** 5–6 narrow layers (e.g., 784→256×6→15), ~0.5–0.6M parameters.  
- **Champion (Part C):** residual MLP `[896, 640, 448, 256, 128]`, ~2.44M parameters.

**Observed behavior:**

- Pancake: strong capacity, but tends to **overfit**; train accuracy very high, val accuracy around 76–77%.  
- Tower: fewer parameters, similar val accuracy to Pancake, but with less overfitting.  
- Champion: more parameters but also residuals, stronger regularization, and augmentation; val accuracy ~80.3%.

**Why do we prefer deep architectures despite the Universal Approximation Theorem?**

The Universal Approximation Theorem (UAT) states that a single hidden layer with enough units can approximate any continuous function on a compact domain. However, it does **not** say anything about:

- How many parameters are required in practice,  
- How easy the function is to learn with gradient descent, or  
- How well such a network will **generalize** on finite, noisy data.

In practice, on image-like tasks (even flattened ones like Quick, Draw!):

1. **Hierarchical representation:** deep networks learn compositional features (edges → shapes → parts → objects). A single very wide layer has to learn all levels of abstraction at once, which is inefficient and harder to optimize.

2. **Parameter efficiency:** depth allows feature reuse. Each additional layer composes previous features to create new ones. A deep 0.5M‑param Tower can rival or beat a much wider 1.6M‑param Pancake because it reuses intermediate representations rather than learning everything in one step.

3. **Optimization and gradient flow:** with BatchNorm (and in our Champion, residual connections), deep networks are **easier to train**: gradients flow better, activations are better scaled, and optimization landscapes are smoother.

4. **Generalization:** empirically, our experiments show:  
   - Pancake: high capacity, higher overfitting, weaker val accuracy.  
   - Tower: lower capacity, similar val.  
   - Champion: depth + residuals + strong regularization provide the best trade-off: stronger capacity **and** better generalization.

So even though, in theory, a single giant hidden layer “can” approximate the right function, in practice a **carefully designed deep architecture** (especially with residuals and normalization) achieves **better accuracy per parameter** and is much easier to train and tune.

### 6.2 Confusion Analysis (Champion on Validation Set)

We generated a **confusion matrix** of the Champion (best_combo) on the validation set using its best checkpoint. The matrix reveals which class pairs the model most frequently confuses.

Typical top confusions include pairs like:

- **Cookie vs Donut:** both are circular, often drawn as a circle with small dots or a hole. Under time pressure, many drawings for these two classes look nearly identical.
- **Soccerball vs Basketball:** both are circles with interior line patterns. The distinction between hexagonal patches (soccerball) and curved panel lines (basketball) is often blurred in 28×28 doodles.

When inspecting actual doodles for these classes:

- Many examples are ambiguous even for humans.  
- The model’s confusion often aligns with our own uncertainty, suggesting the problem is largely **aleatoric uncertainty** (data ambiguity) rather than purely model capacity.

There are also less ambiguous misclassifications (e.g., occasionally mixing “t‑shirt” with another class) that reflect **model limitations**. But overall, for the top confused pairs, the main issue appears to be that the input data itself is noisy and ambiguous, not that the Champion is fundamentally incapable of separating them.

---

## 7. Part E – Rationale for Architecture and Overfitting Control

### 7.1 Why this specific depth and width?

Our architecture choices evolved through experiments:

1. **Start with Pancake and Tower**  
   Pancake verified that simply adding a very wide layer does not solve the problem; it overfits and plateaus in the mid‑70s. Tower showed that deeper networks with fewer parameters can match Pancake performance, supporting the idea of hierarchical features.

2. **Transition to MLPResidual (Champion)**  
   We wanted to exploit depth **and** better gradient flow. Residual connections allowed us to go deeper without the optimization pain of a plain deep MLP. A size of `[896, 640, 448, 256, 128]` uses about 2.44M params: under the 3M budget but large enough to capture complex patterns.

3. **Tuning width and depth within constraints**  
   We tried variants closer to the full 3M budget (~2.9M params) but did not observe a clear improvement over the 2.44M configuration. The 2.44M model with residuals, SiLU, and strong regularization gave the best val accuracy with a good efficiency trade‑off.

### 7.2 How we combated overfitting

We used a combination of techniques:

- **Dropout (0.42):** inside each residual block, forcing the network not to rely on any single neuron.  
- **Weight decay (1.2e‑3):** penalizes large weights; reducing it to 8e‑4 worsened overfitting.  
- **Label smoothing (0.08):** prevents the model from becoming overconfident on noisy labels; increasing to 0.10 hurt performance.  
- **Mixup (0.15):** blends examples and labels, implicitly augmenting the dataset and smoothing decision boundaries.  
- **Input Gaussian noise (0.04):** makes the model invariant to small perturbations in how doodles are drawn.  
- **BatchNorm:** stabilizes activations and provides mild regularization.  
- **OneCycleLR:** helps optimization by ramping up and then decaying the LR; a more aggressive schedule did not help.

Train/val accuracy and loss curves (not shown here) illustrate that the final Champion has a smaller train‑val gap and smoother loss trajectory compared to earlier configurations.

### 7.3 Comparison table (Pancake vs Tower vs Champion)

A summary comparison:

- **Pancake:** ~1.6M params, ~76–77% val, more overfitting.  
- **Tower:** ~0.55M params, ~75–76% val, less overfitting.  
- **Champion:** ~2.44M params, ~80.3% val, best accuracy and good use of the 3M budget.

---

## 8. Summary

- We started from Pancake and Tower to explore width vs depth under the assignment constraints.  
- We then moved to a residual MLP architecture that combined depth and width within the 3M‑parameter and 40‑epoch budget.  
- Through systematic experiments (activation, dropout, label smoothing, weight decay, OneCycle schedule, augmentation strength), we found that:
  - **SiLU** activation,  
  - **Dropout 0.42**,  
  - **Label smoothing 0.08**,  
  - **Weight decay 1.2e‑3**,  
  - **Mixup 0.15 + noise 0.04**,  
  - and a standard **OneCycleLR** schedule  
  gave the best trade‑off between accuracy and generalization.
- Our final Champion (`PA2_best_combo`) achieves around **80.3% validation accuracy** and respects all assignment constraints.  
- Confusion analysis suggests that the remaining misclassifications are largely due to inherent ambiguity in Quick, Draw! doodles, not just model capacity.
