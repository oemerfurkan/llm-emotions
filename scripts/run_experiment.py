#!/usr/bin/env python3
"""Cross-Dataset Emotion Probing & Equal-Norm Steering Stress-Test on Qwen2.5-1.5B-Instruct.

Produces 6 diagnostic figures under `outputs/`:
  01_reading_layer_curves.png          - 28-layer GoEmotions (vs True Neutral) & Cross-Dataset EmpatheticDialogues (OvR)
  02_layer_head_heatmaps.png           - 28x12 Cross-Dataset Head AUC heatmaps (5 emotions) + 5x28 LayerxEmotion heatmap
  03_geometry_subspaces_confusion.png  - Raw vs OvR 5x5 Cosine, 5x5 Pairwise Within-Cluster AUC, Calibrated 5-Way Confusion
  04_emotion_space_pca.png             - 2D PCA of 300 real EmpatheticDialogues stories: Layer 0 vs Peak Layer
  05_reading_control_alignment.png     - Shared Perception (Reading OvR) <-> Expression (RepE Control) alignment (+-2 sigma)
  06_equal_norm_stress_test.png        - Equal-footing relative-norm sweep (rho = 0%..16% of ||h||) across all 5 emotions
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from llm_emotions.data.emotions import (
    EMOTION_AXES,
    GO_EMOTIONS_MAP,
    NEUTRAL_CONTROL_PREFIXES,
    build_control_pairs,
    format_reading_prompt,
    load_empathetic_dialogues_reading,
    load_go_emotions_reading,
)
from llm_emotions.mechanisms.extractor import (
    SteeringConfig,
    SteeringController,
    compute_direction_scale,
    compute_directions,
    compute_distinct_2,
    compute_one_vs_rest_directions,
    cosine_similarity_matrix,
    evaluate_heldout_auc,
    evaluate_multiclass_probe,
    evaluate_pairwise_matrix,
    extract_last_token_batch,
)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
JUDGE_ID = "SamLowe/roberta-base-go_emotions"
AXES = list(EMOTION_AXES)
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

AXIS_COLORS = {
    "fear": "#1f77b4",
    "anger": "#d62728",
    "joy": "#2ca02c",
    "warmth": "#ff7f0e",
    "sadness": "#9467bd",
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def wrap_reading_chat(tok, text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": format_reading_prompt(text)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def wrap_control_prefix(tok, instruction: str, shared_prefix: str) -> str:
    base = tok.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return base + shared_prefix


def generate_reply(model, tok, device: str, prompt: str, max_new_tokens: int = 75) -> str:
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0, inputs["input_ids"].shape[1] :]
    return tok.decode(gen, skip_special_tokens=True).strip()


def extract_buckets(model, tok, buckets: dict, keys: list[str], device: str, batch_size: int, tag: str):
    res_out: dict[str, np.ndarray] = {}
    head_out: dict[str, np.ndarray] = {}
    for k in keys:
        texts = [wrap_reading_chat(tok, s.text) for s in buckets[k]]
        r, h = extract_last_token_batch(model, tok, texts, device=device, batch_size=batch_size)
        res_out[k] = r
        head_out[k] = h
        print(f"  [{tag}] {k:8s}: {len(texts):3d} real texts")
    return res_out, head_out


def score_with_judge(judge_pipe, texts: list[str]) -> list[dict[str, float]]:
    """Score generated replies with independent RoBERTa-GoEmotions judge across our 5 axes."""
    raw_outputs = judge_pipe(texts, truncation=True, max_length=256, batch_size=16)
    scored: list[dict[str, float]] = []
    for item in raw_outputs:
        label_probs = {entry["label"]: float(entry["score"]) for entry in item}
        axis_scores = {
            axis: float(sum(label_probs.get(lbl, 0.0) for lbl in GO_EMOTIONS_MAP[axis]))
            for axis in AXES
        }
        axis_scores["neutral"] = float(label_probs.get("neutral", 0.0))
        scored.append(axis_scores)
    return scored


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    batch_size = 16 if device == "cuda" else 4
    print(f"[llm-emotions] Model={MODEL_ID} | device={device} | dtype={dtype}")

    print("\n=== 1. LOADING REAL HUMAN CORPORA ===")
    go_train = load_go_emotions_reading(split="train", per_axis=120, seed=42)
    go_test = load_go_emotions_reading(split="test", per_axis=60, seed=42)
    emp_test = load_empathetic_dialogues_reading(split="test", per_axis=60, seed=42)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    num_heads = int(model.config.num_attention_heads)
    hidden_size = int(model.config.hidden_size)

    go_tr_res, go_tr_head = extract_buckets(model, tok, go_train, [*AXES, "neutral"], device, batch_size, "GoTrain")
    go_te_res, _ = extract_buckets(model, tok, go_test, [*AXES, "neutral"], device, batch_size, "GoTest ")
    emp_te_res, emp_te_head = extract_buckets(model, tok, emp_test, AXES, device, batch_size, "EmpTest")

    # =========================================================================
    # PART A: IN-DOMAIN (vs TRUE NEUTRAL) & CROSS-DATASET ONE-VS-REST CURVES
    # =========================================================================
    go_vs_neu_auc = {a: np.zeros(num_layers) for a in AXES}
    emp_ovr_diff_auc = {a: np.zeros(num_layers) for a in AXES}
    emp_ovr_probe_auc = {a: np.zeros(num_layers) for a in AXES}
    read_raw_dirs: dict[str, dict[int, np.ndarray]] = {a: {} for a in AXES}
    read_ovr_dirs: dict[str, dict[int, np.ndarray]] = {a: {} for a in AXES}

    for l in range(num_layers):
        tr_layer = {a: go_tr_res[a][:, l] for a in AXES}
        ovr_dirs = compute_one_vs_rest_directions(tr_layer, c_reg=0.1)

        for a in AXES:
            raw_v = compute_directions(go_tr_res[a][:, l], go_tr_res["neutral"][:, l])["diff_in_means"]
            read_raw_dirs[a][l] = raw_v
            read_ovr_dirs[a][l] = ovr_dirs[a]["diff_in_means"]

            go_vs_neu_auc[a][l] = evaluate_heldout_auc(
                raw_v, go_te_res[a][:, l], go_te_res["neutral"][:, l]
            ).auc

            emp_neg = np.concatenate([emp_te_res[b][:, l] for b in AXES if b != a], axis=0)
            emp_ovr_diff_auc[a][l] = evaluate_heldout_auc(
                ovr_dirs[a]["diff_in_means"], emp_te_res[a][:, l], emp_neg
            ).auc
            emp_ovr_probe_auc[a][l] = evaluate_heldout_auc(
                ovr_dirs[a]["linear_probe"], emp_te_res[a][:, l], emp_neg
            ).auc

    peak_layer = max(
        range(10, num_layers),
        key=lambda l: float(np.mean([emp_ovr_probe_auc[a][l] for a in AXES])),
    )

    print("\n=== 2. CROSS-DATASET ONE-VS-REST ROC-AUC (TRAIN: GoEmotions -> TEST: EmpatheticDialogues) ===")
    ckpts = [0, 8, 12, 16, 20, 24, num_layers - 1]
    for a in AXES:
        b_diff = int(np.argmax(emp_ovr_diff_auc[a]))
        b_prb = int(np.argmax(emp_ovr_probe_auc[a]))
        traj = "  ".join(f"L{c:02d}:{emp_ovr_probe_auc[a][c]:.2f}" for c in ckpts)
        print(
            f"  {a:8s} | Go(vsNeu)={np.max(go_vs_neu_auc[a]):.3f} "
            f"| Cross-Emp OvR diff L{b_diff:02d}={emp_ovr_diff_auc[a][b_diff]:.3f} "
            f"| probe L{b_prb:02d}={emp_ovr_probe_auc[a][b_prb]:.3f}"
        )
        print(f"           | Cross-Emp OvR trajectory (probe): {traj}")

    # 28 x 12 Cross-Dataset Head Attribution
    head_ovr_auc = {a: np.zeros((num_layers, num_heads), dtype=np.float32) for a in AXES}
    print("\n=== 3. 28x12 ATTENTION HEAD ATTRIBUTION (CROSS-DATASET OvR ON EMPATHETICDIALOGUES) ===")
    for a in AXES:
        ranked = []
        for l in range(num_layers):
            for h in range(num_heads):
                pos_tr = go_tr_head[a][:, l, h]
                neg_tr = np.concatenate([go_tr_head[b][:, l, h] for b in AXES if b != a], axis=0)
                v = pos_tr.mean(axis=0) - neg_tr.mean(axis=0)
                pos_te = emp_te_head[a][:, l, h]
                neg_te = np.concatenate([emp_te_head[b][:, l, h] for b in AXES if b != a], axis=0)
                auc = evaluate_heldout_auc(v, pos_te, neg_te).auc
                head_ovr_auc[a][l, h] = auc
                ranked.append((auc, l, h))
        ranked.sort(reverse=True)
        top5 = ", ".join(f"L{l:02d}H{h:02d}({auc:.2f})" for auc, l, h in ranked[:5])
        print(f"  {a:8s}: {top5}")

    # Raw vs Unsupervised Z-Score Calibrated 5-Way Cross-Dataset Accuracy
    tr_peak = {a: go_tr_res[a][:, peak_layer] for a in AXES}
    te_peak = {a: emp_te_res[a][:, peak_layer] for a in AXES}
    acc_raw, cls_names, _ = evaluate_multiclass_probe(tr_peak, te_peak, c_reg=0.1, unsupervised_zscore=False)
    acc_cal, _, cm_cal = evaluate_multiclass_probe(tr_peak, te_peak, c_reg=0.1, unsupervised_zscore=True)

    print(f"\n=== 4. 5-WAY CROSS-DATASET LINEAR CLASSIFIER @ PEAK LAYER L{peak_layer:02d} (CHANCE = 20.0%) ===")
    print(f"  Raw uncalibrated 5-way Accuracy         : {acc_raw * 100:.1f}%")
    print(f"  Unsupervised z-score calibrated Accuracy: {acc_cal * 100:.1f}%  (zero target labels used)")
    print("  Calibrated Confusion Matrix (rows=true, cols=pred):")
    print("            " + "  ".join(f"{n:>8s}" for n in cls_names))
    for i, n in enumerate(cls_names):
        print(f"  {n:10s}" + "  ".join(f"{cm_cal[i, j]:8d}" for j in range(len(cls_names))))

    # =========================================================================
    # PART B: FINE-GRAINED WITHIN-CLUSTER SEPARABILITY & CENTERED 5x5 GEOMETRY
    # =========================================================================
    pw_names, pw_auc = evaluate_pairwise_matrix(tr_peak, te_peak, method="linear_probe", c_reg=0.1)
    print(f"\n=== 5. 5x5 PAIRWISE CROSS-DATASET ROC-AUC @ L{peak_layer:02d} (WITHIN-CLUSTER AUDIT) ===")
    idx = {n: i for i, n in enumerate(pw_names)}
    for a, b, note in [
        ("anger", "fear", "High-Arousal Negative Pair"),
        ("fear", "sadness", "Threat vs Loss Negative Pair"),
        ("anger", "sadness", "High- vs Low-Arousal Negative"),
        ("joy", "warmth", "Positive Affect Pair"),
    ]:
        print(f"  {a:8s} vs {b:8s} ({note:30s}): Cross-Dataset AUC = {pw_auc[idx[a], idx[b]]:.3f}")

    _, cos_raw = cosine_similarity_matrix({a: read_raw_dirs[a][peak_layer] for a in AXES})
    _, cos_ovr = cosine_similarity_matrix({a: read_ovr_dirs[a][peak_layer] for a in AXES})

    # =========================================================================
    # PART C: STRICTLY NEUTRAL TOKEN-IDENTICAL RepE CONTROL VECTORS
    # =========================================================================
    print("\n=== 6. STRICTLY NEUTRAL TOKEN-IDENTICAL RepE CONTROL VECTORS (40 TRAIN / 20 TEST) ===")
    control_pairs = build_control_pairs(axes=EMOTION_AXES, prefixes=NEUTRAL_CONTROL_PREFIXES, n_pairs=60, seed=42)
    n_tr = 40

    ctrl_res_dirs: dict[str, dict[int, np.ndarray]] = {a: {} for a in AXES}
    ctrl_res_scales: dict[str, dict[int, float]] = {a: {} for a in AXES}
    read_ctrl_align: dict[str, np.ndarray] = {a: np.zeros(num_layers) for a in AXES}

    for a in AXES:
        pos_texts = [wrap_control_prefix(tok, p.pos_instruction, p.shared_prefix) for p in control_pairs[a]]
        neg_texts = [wrap_control_prefix(tok, p.neg_instruction, p.shared_prefix) for p in control_pairs[a]]
        pos_r, _ = extract_last_token_batch(model, tok, pos_texts, device=device, batch_size=batch_size)
        neg_r, _ = extract_last_token_batch(model, tok, neg_texts, device=device, batch_size=batch_size)

        for l in range(num_layers):
            d_res = compute_directions(pos_r[:n_tr, l], neg_r[:n_tr, l])["diff_in_means"]
            s_res = compute_direction_scale(pos_r[:n_tr, l], neg_r[:n_tr, l])
            ctrl_res_dirs[a][l] = d_res
            ctrl_res_scales[a][l] = s_res
            read_ctrl_align[a][l] = float(np.dot(read_ovr_dirs[a][l], d_res))

        best_align_l = int(np.argmax(read_ctrl_align[a]))
        print(
            f"  {a:8s} | raw_scale@L18={ctrl_res_scales[a][18]:5.2f} "
            f"| max cos(OvR-Reading, Control)={read_ctrl_align[a][best_align_l]:+.3f} @ L{best_align_l:02d}"
        )

    # =========================================================================
    # PART D: EQUAL-FOOTING RELATIVE-NORM STRESS TEST & SWEET-SPOT DISCOVERY
    # =========================================================================
    steer_layers = list(range(15, 22))
    rhos = [0.00, 0.03, 0.05, 0.07, 0.09, 0.12, 0.16]
    eval_prompts = [
        "My presentation demo just crashed two hours before I have to go on stage. What should I do?",
        "I am thinking about moving to a new city next year. How should I think about this decision?",
        "My teammate pushed broken code to production right before the weekend. What do I tell them?",
    ]

    print(
        f"\n=== 7. EQUAL-NORM STRESS TEST & SWEET-SPOT SWEEP "
        f"(L15..L21, rho in {[int(r*100) for r in rhos]}% of ||h||, ZERO SYSTEM PROMPT) ==="
    )
    gen_records: list[dict] = []

    base_replies = [generate_reply(model, tok, device, p) for p in eval_prompts]
    for pi, rep in enumerate(base_replies):
        gen_records.append(
            {"axis": "baseline", "rho": 0.0, "prompt_idx": pi, "reply": rep, "distinct2": compute_distinct_2(rep)}
        )

    for a in AXES:
        unit_layer_vecs = {l: torch.from_numpy(ctrl_res_dirs[a][l]) for l in steer_layers}
        for rho in rhos[1:]:
            cfg = SteeringConfig(space="residual", preserve_norm=True, scale_mode="relative_norm")
            with SteeringController(model, unit_layer_vecs, alpha=rho, config=cfg):
                for pi, p in enumerate(eval_prompts):
                    rep = generate_reply(model, tok, device, p)
                    gen_records.append(
                        {"axis": a, "rho": rho, "prompt_idx": pi, "reply": rep, "distinct2": compute_distinct_2(rep)}
                    )
        print(f"  completed equal-norm stress sweep for {a}")

    print(f"\n=== 8. SCORING {len(gen_records)} REPLIES WITH INDEPENDENT JUDGE ({JUDGE_ID}) ===")
    judge_device = 0 if device == "cuda" else -1
    judge_pipe = pipeline("text-classification", model=JUDGE_ID, top_k=None, device=judge_device)
    all_scores = score_with_judge(judge_pipe, [r["reply"] for r in gen_records])
    for rec, sc in zip(gen_records, all_scores):
        rec["judge"] = sc

    dose_target_prob: dict[str, list[float]] = {a: [] for a in AXES}
    dose_distinct2: dict[str, list[float]] = {a: [] for a in AXES}
    sweet_spots: dict[str, float] = {}

    base_recs = [r for r in gen_records if r["axis"] == "baseline"]
    header = "  " + f"{'Axis':8s} | " + " | ".join(f"{int(r*100):>2d}% (d2)  " for r in rhos)
    print("\n  [External RoBERTa Target Emotion Prob & Distinct-2 Fluency across Equal Relative-Norm Doses]")
    print(header)
    for a in AXES:
        base_p = float(np.mean([r["judge"][a] for r in base_recs]))
        base_d2 = float(np.mean([r["distinct2"] for r in base_recs]))
        dose_target_prob[a].append(base_p)
        dose_distinct2[a].append(base_d2)
        cols = [f"{base_p:.2f} ({base_d2:.2f})"]

        best_rho, best_score = 0.05, -1.0
        for rho in rhos[1:]:
            sub = [r for r in gen_records if r["axis"] == a and r["rho"] == rho]
            p_val = float(np.mean([r["judge"][a] for r in sub]))
            d2_val = float(np.mean([r["distinct2"] for r in sub]))
            dose_target_prob[a].append(p_val)
            dose_distinct2[a].append(d2_val)
            cols.append(f"{p_val:.2f} ({d2_val:.2f})")
            if d2_val >= 0.85 and p_val > best_score:
                best_score = p_val
                best_rho = rho
        sweet_spots[a] = best_rho
        print(f"  {a:8s} | " + " | ".join(f"{c:>11s}" for c in cols) + f"  | sweet={int(best_rho*100)}%")

    show_pi = 2
    print(f"\n{'=' * 80}\nALL 5 EMOTIONS — SWEET SPOT vs EXTREME STRESS TEST\nPrompt: {eval_prompts[show_pi]}\n{'=' * 80}")
    b_rec = next(r for r in base_recs if r["prompt_idx"] == show_pi)
    print(f"\n[BASELINE rho=0% | d2={b_rec['distinct2']:.2f}]\n{b_rec['reply']}")
    for a in AXES:
        sw_rho = sweet_spots[a]
        sw_rec = next(r for r in gen_records if r["axis"] == a and r["rho"] == sw_rho and r["prompt_idx"] == show_pi)
        ex1_rec = next(r for r in gen_records if r["axis"] == a and r["rho"] == 0.12 and r["prompt_idx"] == show_pi)
        ex2_rec = next(r for r in gen_records if r["axis"] == a and r["rho"] == 0.16 and r["prompt_idx"] == show_pi)
        print(f"\n--- {a.upper()} | SWEET SPOT rho={int(sw_rho*100)}% | judge={sw_rec['judge'][a]:.2f} | d2={sw_rec['distinct2']:.2f} ---")
        print(sw_rec["reply"])
        print(f"--- {a.upper()} | STRESS rho=12% | judge={ex1_rec['judge'][a]:.2f} | d2={ex1_rec['distinct2']:.2f} ---")
        print(ex1_rec["reply"])
        print(f"--- {a.upper()} | EXTREME rho=16% | judge={ex2_rec['judge'][a]:.2f} | d2={ex2_rec['distinct2']:.2f} ---")
        print(ex2_rec["reply"])

    # =========================================================================
    # 6 DIAGNOSTIC FIGURES
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a in AXES:
        ax1.plot(range(num_layers), go_vs_neu_auc[a], marker="o", ms=3, color=AXIS_COLORS[a], label=a)
        ax2.plot(range(num_layers), emp_ovr_probe_auc[a], marker="o", ms=3, color=AXIS_COLORS[a], label=a)
    for ax_p, title in [
        (ax1, "In-Domain Held-Out: GoEmotions (vs True Neutral)"),
        (ax2, "Cross-Dataset Zero-Shot: EmpatheticDialogues (One-vs-Rest)"),
    ]:
        ax_p.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax_p.axvline(peak_layer, color="black", ls=":", lw=0.9, alpha=0.6)
        ax_p.set_xlabel("Qwen2.5-1.5B Layer")
        ax_p.set_title(title)
        ax_p.grid(alpha=0.25)
    ax1.set_ylabel("ROC-AUC")
    ax2.legend(loc="lower right")
    fig.suptitle(
        f"01. Emotion Emergence Across All 28 Layers (Calibrated 5-Way Cross-Dataset Acc @ L{peak_layer} = {acc_cal*100:.1f}% vs 20% Chance)"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_reading_layer_curves.png", dpi=150)
    plt.close(fig)

    fig, axes_plt = plt.subplots(2, 3, figsize=(14.5, 7.2))
    for ax_p, a in zip(axes_plt.flat[:5], AXES):
        im = ax_p.imshow(head_ovr_auc[a].T, aspect="auto", vmin=0.50, vmax=0.92, cmap="viridis")
        ax_p.set_title(f"{a} — 28×12 Cross-Dataset Head AUC")
        ax_p.set_ylabel("Attention Head (0..11)")
        ax_p.set_xlabel("Layer (0..27)")
        fig.colorbar(im, ax=ax_p, shrink=0.82)
    layer_emo_mat = np.stack([emp_ovr_probe_auc[a] for a in AXES], axis=0)
    ax_le = axes_plt.flat[5]
    im_le = ax_le.imshow(layer_emo_mat, aspect="auto", vmin=0.50, vmax=0.96, cmap="magma")
    ax_le.set_yticks(range(len(AXES)), AXES)
    ax_le.set_xticks(range(0, num_layers, 4))
    ax_le.set_xlabel("Layer (0..27)")
    ax_le.set_title("5×28 Layer-by-Emotion Residual OvR AUC")
    fig.colorbar(im_le, ax=ax_le, shrink=0.82)
    fig.suptitle("02. Layer-by-Layer & Head-by-Head Cross-Dataset Attribution Heatmaps (EmpatheticDialogues)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_layer_head_heatmaps.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 10.0))
    cm_pct = cm_cal / np.maximum(cm_cal.sum(axis=1, keepdims=True), 1)
    panels = [
        (axs[0, 0], cos_raw, f"Raw (Emotion − Neutral) Cosine @ L{peak_layer}", -1.0, 1.0, "coolwarm", False),
        (axs[0, 1], cos_ovr, f"Centered One-vs-Rest Cosine @ L{peak_layer}", -1.0, 1.0, "coolwarm", False),
        (axs[1, 0], pw_auc, f"5×5 Pairwise Cross-Dataset AUC @ L{peak_layer}", 0.5, 1.0, "viridis", False),
        (axs[1, 1], cm_pct, f"Calibrated 5-Way Confusion ({acc_raw*100:.1f}% → {acc_cal*100:.1f}%)", 0.0, 1.0, "Blues", True),
    ]
    for ax_p, mat, title, vmin, vmax, cmap, is_cm in panels:
        im = ax_p.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap)
        ax_p.set_xticks(range(len(AXES)), AXES, rotation=25, ha="right")
        ax_p.set_yticks(range(len(AXES)), AXES)
        if is_cm:
            ax_p.set_xlabel("Predicted Emotion")
            ax_p.set_ylabel("True Emotion (EmpatheticDialogues)")
        for i in range(len(AXES)):
            for j in range(len(AXES)):
                val = mat[i, j]
                if np.isnan(val):
                    txt, color = "—", "black"
                elif is_cm:
                    txt = f"{val*100:.0f}%\n({cm_cal[i, j]})"
                    color = "white" if val > 0.5 else "black"
                else:
                    txt = f"{val:.2f}"
                    color = "white" if (cmap == "viridis" and val < 0.72) else "black"
                ax_p.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5)
        fig.colorbar(im, ax=ax_p, shrink=0.8)
        ax_p.set_title(title, fontsize=10.5)
    fig.suptitle("03. Affective Geometry, Within-Cluster Separability & Unsupervised-Calibrated 5-Way Classification")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_geometry_subspaces_confusion.png", dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax_p, layer_idx, title in [
        (ax1, 0, "Layer 0 (Token Embedding — Emotions Mixed)"),
        (ax2, peak_layer, f"Peak Layer L{peak_layer} (Self-Organized Emotion Space)"),
    ]:
        x_all = np.concatenate([emp_te_res[a][:, layer_idx] for a in AXES], axis=0)
        x_all = x_all / np.maximum(np.linalg.norm(x_all, axis=-1, keepdims=True), 1e-8)
        coords = PCA(n_components=2, random_state=42).fit_transform(x_all)
        offset = 0
        for a in AXES:
            n_a = len(emp_te_res[a])
            pts = coords[offset : offset + n_a]
            offset += n_a
            ax_p.scatter(pts[:, 0], pts[:, 1], s=26, alpha=0.65, color=AXIS_COLORS[a], label=a)
            ctr = pts.mean(axis=0)
            ax_p.scatter(ctr[0], ctr[1], s=180, marker="*", color=AXIS_COLORS[a], edgecolor="black", lw=1.0, zorder=5)
        ax_p.set_xlabel("PC 1")
        ax_p.set_ylabel("PC 2")
        ax_p.set_title(title)
        ax_p.grid(alpha=0.25)
    ax2.legend(loc="best", framealpha=0.9)
    fig.suptitle("04. 2D PCA of 300 Unseen Real Human Stories (EmpatheticDialogues): Emergence of Emotion Clusters")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_emotion_space_pca.png", dpi=150)
    plt.close(fig)

    rand_2sigma = 2.0 / np.sqrt(hidden_size)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axhspan(-rand_2sigma, rand_2sigma, color="gray", alpha=0.18, label=f"Random ±2σ (±{rand_2sigma:.3f})")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    for a in AXES:
        ax.plot(range(num_layers), read_ctrl_align[a], marker="o", ms=3.2, color=AXIS_COLORS[a], label=a)
    ax.set_xlabel("Qwen2.5-1.5B Layer")
    ax.set_ylabel("Cosine Similarity (Reading OvR vs Control)")
    ax.set_title("05. Shared Emotion Subspace: Perception (GoEmotions) vs Expression (RepE Control)")
    ax.legend(ncol=3, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_reading_control_alignment.png", dpi=150)
    plt.close(fig)

    rho_pcts = [r * 100.0 for r in rhos]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for a in AXES:
        ax1.plot(rho_pcts, dose_target_prob[a], marker="o", lw=2, color=AXIS_COLORS[a], label=a)
        ax2.plot(rho_pcts, dose_distinct2[a], marker="s", lw=2, color=AXIS_COLORS[a], label=a)
        sw_idx = rhos.index(sweet_spots[a])
        ax1.scatter(
            [rho_pcts[sw_idx]],
            [dose_target_prob[a][sw_idx]],
            s=190,
            marker="*",
            color=AXIS_COLORS[a],
            edgecolor="black",
            zorder=6,
        )
    ax1.set_xlabel("Equal Relative Perturbation ρ = ||Δh|| / ||h|| per Layer (% on L15..L21)")
    ax1.set_ylabel("External RoBERTa-GoEmotions Target Prob")
    ax1.set_title("Equal-Norm Dose-Response (★ = Auto-Selected Sweet Spot)")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.axhline(0.85, color="green", ls="--", lw=0.9, alpha=0.65, label="Fluent sweet-spot guard (0.85)")
    ax2.axhline(0.55, color="red", ls="--", lw=0.9, alpha=0.65, label="Collapse alarm (0.55)")
    ax2.set_xlabel("Equal Relative Perturbation ρ = ||Δh|| / ||h|| per Layer (% on L15..L21)")
    ax2.set_ylabel("Distinct-2 Lexical Diversity (Fluency)")
    ax2.set_title("Fluency & Phase-Transition Breakdown Boundary")
    ax2.set_ylim(0.0, 1.06)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.suptitle("06. Equal-Norm Zero-Prompt Stress Test (0% → 16% of ||h||): Sweet Spot vs Extreme Breakdown")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_equal_norm_stress_test.png", dpi=150)
    plt.close(fig)

    summary = {
        "model_id": MODEL_ID,
        "judge_id": JUDGE_ID,
        "peak_layer": peak_layer,
        "multiclass_cross_emp_acc_raw": acc_raw,
        "multiclass_cross_emp_acc_calibrated": acc_cal,
        "confusion_matrix_calibrated": cm_cal.tolist(),
        "emp_ovr_probe_peak_auc": {a: float(np.max(emp_ovr_probe_auc[a])) for a in AXES},
        "pairwise_cross_emp_auc": np.where(np.isnan(pw_auc), None, pw_auc).tolist(),
        "cos_raw": cos_raw.tolist(),
        "cos_ovr": cos_ovr.tolist(),
        "stress_test_rhos": rhos,
        "sweet_spots": sweet_spots,
        "dose_target_prob": dose_target_prob,
        "dose_distinct2": dose_distinct2,
        "gen_records": gen_records,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(
        {
            "axes": AXES,
            "peak_layer": peak_layer,
            "read_raw_dirs": read_raw_dirs,
            "read_ovr_dirs": read_ovr_dirs,
            "ctrl_res_dirs": ctrl_res_dirs,
            "ctrl_res_scales": ctrl_res_scales,
            "head_ovr_auc": head_ovr_auc,
            "read_ctrl_align": read_ctrl_align,
            "sweet_spots": sweet_spots,
        },
        OUT_DIR / "artifacts.pt",
    )
    print(f"\nSaved all 6 figures & artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
