# llm-emotions

Probing, visualizing, and steering internal emotion representations inside frozen LLMs — **no emotional system prompts, no fine-tuning**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oemerfurkan/llm-emotions/blob/main/notebooks/00_llm_emotions_lab.ipynb)

## Overview

`llm-emotions` investigates how affective concepts (`fear`, `anger`, `joy`, `warmth`, `sadness`) emerge, organize geometrically, and causally steer generation inside a frozen `Qwen2.5-1.5B-Instruct` (`28 layers`, `hidden=1536`, `12 Q : 2 KV` GQA).

---

## Empirical Findings (`Qwen2.5-1.5B-Instruct`, Frozen Weights)

| Experiment | Observed Result |
| :--- | :--- |
| **Cross-Dataset OvR ROC-AUC** (`GoEmotions` → unseen `EmpatheticDialogues`) | **`0.901 – 0.946`** across all 5 axes (`L00`: `0.51–0.64` → `L17–L23` peak) |
| **Within-Cluster Cross-Dataset Separability (`L21`)** | `anger vs fear = 0.942`, `fear vs sadness = 0.987`, `anger vs sadness = 0.953`, `joy vs warmth = 0.844` |
| **Zero-Shot 5-Way Cross-Dataset Accuracy (`L21`, chance = `20%`)** | `46.7%` raw → **`58.3%`** with unsupervised z-score domain alignment (`0` target labels) |
| **Perception ↔ Expression Shared Subspace (`Reading OvR` vs `RepE Control`)** | **`+0.188` to `+0.495`** cosine similarity (`7.5σ – 20σ` above `±0.051` random `2σ` band) |
| **Zero-Prompt Relative-Norm Steering (`L15..L21`, `ρ = ‖Δh‖ / ‖h‖`)** | **`ρ ∈ [3%, 6.5%]`**: clear tone shift with fluency `Distinct-2 ≥ 0.96`; **`ρ ≥ 9%–16%`**: extreme saturation / RLHF breakdown boundary |

---

### 1. Emotion Emergence Across All 28 Layers
Linear probes fit strictly on single-label Reddit utterances (`GoEmotions`) at the pre-generation boundary (`<|im_start|>assistant\n`) start near chance at Layer 0 and climb sharply to `0.90–0.95` ROC-AUC on unseen personal stories (`EmpatheticDialogues`).

![01. Emotion Emergence Across All 28 Layers](docs/figures/01_reading_layer_curves.png)

### 2. Layer-by-Layer & Head-by-Head Attribution Heatmaps
Sparse late-middle attention heads (`L15–L27`) carry strong cross-dataset emotion signal (with `L20H11` emerging as a shared hub head across `anger=0.95`, `fear=0.86`, `warmth=0.85`).

![02. Layer-by-Layer & Head-by-Head Heatmaps](docs/figures/02_layer_head_heatmaps.png)

### 3. Affective Geometry, Within-Cluster Separability & Calibrated Confusion Matrix
Centering directions (`One-vs-Rest`) reveals clean bipolar Valence–Arousal structure (`-0.60` to `-0.84` between positive and negative clusters) while preserving `0.84–0.99` pairwise cross-dataset separability within every cluster.

![03. Affective Geometry & Within-Cluster Separability](docs/figures/03_geometry_subspaces_confusion.png)

### 4. Unsupervised 2D PCA Emergence (`Layer 0` vs `Peak Layer L21`)
Pure unsupervised 2D PCA over 300 unseen real human stories (`EmpatheticDialogues`): completely mixed at `Layer 0`, self-organized into distinct positive (`joy`, `warmth`) and negative (`fear`, `anger`, `sadness`) affective clusters by `Layer 21`.

![04. 2D PCA of 300 Real Human Stories](docs/figures/04_emotion_space_pca.jpg)

### 5. Shared Emotion Subspace — Perception (`GoEmotions`) vs Expression (`RepE Control`)
Third-person emotion perception vectors (`GoEmotions` Reading) and first-person neutral-prefix generation vectors (`RepE Control`) converge in `L15–L25` up to `~20σ` above random chance.

![05. Perception vs Expression Subspace Alignment](docs/figures/05_reading_control_alignment.jpg)

### 6. Equal-Norm Zero-Prompt Stress Test (`ρ = 0% → 16%` of `‖h‖`)
Normalizing every emotion axis to the exact same angular step per layer (`ρ = ‖Δh‖ / ‖h‖` across `L15..L21`, zero emotional system prompt) maps both each emotion's fluent working zone (`3%–7%`) and its extreme breakdown limit (`12%–16%`), scored independently by `SamLowe/roberta-base-go_emotions` and `Distinct-2`.

![06. Equal-Norm Zero-Prompt Stress Test](docs/figures/06_equal_norm_stress_test.png)

---

## Repository Structure

```text
llm_emotions/
  data/emotions.py           # GoEmotions & EmpatheticDialogues loaders + neutral RepE control pairs
  mechanisms/extractor.py    # ActivationCapture, batched pooling, OvR/pairwise/calibrated probes, relative-norm SteeringController
scripts/
  xray_qwen.py               # Live Qwen2.5 tensor shapes, GQA DynamicCache & Shannon entropy X-Ray
  run_experiment.py          # End-to-end probing, 6-figure visual suite & equal-norm steering stress test
notebooks/
  00_llm_emotions_lab.ipynb  # Master Colab T4 notebook (X-Ray + experiments + 6 plots + interactive sandbox)
docs/
  figures/                   # Verified plots from Qwen2.5-1.5B-Instruct on Colab T4
tests/
  test_extractor.py          # Hooks, zero-alpha exact identity, norm preservation, relative-norm invariance, orthogonality
  test_emotions.py           # Label maps, filtering, right-padded batch equivalence, OvR, calibrated multiclass & distinct-2
```

## Quick Start

```bash
# Local CPU unit tests (no large model download required)
pip install -e ".[dev]"
pytest -v
```

Run the full GPU experiment directly in Google Colab (T4 GPU):
- [Open `notebooks/00_llm_emotions_lab.ipynb` in Colab](https://colab.research.google.com/github/oemerfurkan/llm-emotions/blob/main/notebooks/00_llm_emotions_lab.ipynb)
