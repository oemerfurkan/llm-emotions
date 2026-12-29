"""Unit tests for real emotion dataset utilities, label maps, zero-leakage formatting, and probes."""

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from llm_emotions.data.emotions import (
    EMOTION_AXES,
    EMPATHETIC_MAP,
    GO_EMOTIONS_LABEL_NAMES,
    GO_EMOTIONS_MAP,
    _bucket_and_sample,
    build_control_pairs,
    format_reading_prompt,
)
from llm_emotions.mechanisms.extractor import (
    ActivationCapture,
    compute_direction_scale,
    compute_distinct_2,
    compute_one_vs_rest_directions,
    evaluate_heldout_auc,
    evaluate_multiclass_probe,
    evaluate_pairwise_matrix,
)


def test_label_maps_are_valid_and_disjoint():
    all_go = set(GO_EMOTIONS_LABEL_NAMES)
    seen_go: set[str] = set()
    for axis in (*EMOTION_AXES, "neutral"):
        assert axis in GO_EMOTIONS_MAP
        labels = GO_EMOTIONS_MAP[axis]
        assert labels.issubset(all_go), f"Unknown GoEmotions labels: {labels - all_go}"
        assert seen_go.isdisjoint(labels), f"Overlapping GoEmotions labels on {axis}"
        seen_go |= labels
    for axis in EMOTION_AXES:
        assert axis in EMPATHETIC_MAP
    assert "neutral" not in EMPATHETIC_MAP


def test_bucket_and_sample_filters_noise_and_deduplicates():
    records = [
        ("Too short", "fear"),
        ("Check out https://example.com right now please!", "fear"),
        ("Hello [NAME] I am really scared about this exam tomorrow.", "fear"),
        ("I am genuinely terrified about walking home alone tonight in the dark.", "fear"),
        ("I am genuinely terrified about walking home alone tonight in the dark.", "fear"),
        ("I am so frustrated because the server crashed right before our launch.", "anger"),
    ]
    out = _bucket_and_sample(records, GO_EMOTIONS_MAP, source="unit", per_axis=10, seed=0)
    assert len(out["fear"]) == 1
    assert len(out["anger"]) == 1
    assert len(out["joy"]) == 0


def test_reading_prompt_is_emotion_agnostic_and_control_pairs_are_token_identical():
    p = format_reading_prompt("I got the job offer today after months of trying!")
    assert "Message:" in p
    assert "Emotional state:" in p
    for axis in EMOTION_AXES:
        assert axis not in p.lower()

    pairs = build_control_pairs(n_pairs=15, seed=7)
    for axis in EMOTION_AXES:
        assert len(pairs[axis]) == 15
        for cp in pairs[axis]:
            assert cp.pos_instruction != cp.neg_instruction
            assert len(cp.shared_prefix) >= 8


def test_right_padded_batch_last_token_matches_single_forward():
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()

    seqs = [
        torch.tensor([10, 20, 30, 40, 50]),
        torch.tensor([11, 22, 33, 44, 55, 66, 77, 88]),
        torch.tensor([5, 6, 7]),
    ]
    max_len = max(len(s) for s in seqs)
    batch_ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        batch_ids[i, : len(s)] = s
        attn_mask[i, : len(s)] = 1

    with ActivationCapture(model) as cap:
        with torch.no_grad():
            _ = model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False)
        res_batch, head_batch = cap.pool_batch_last_token(attn_mask)

        for i, s in enumerate(seqs):
            cap.clear()
            with torch.no_grad():
                _ = model(input_ids=s.unsqueeze(0), use_cache=False)
            res_single, head_single = cap.pool(prompt_len=len(s), mode="last_prompt")
            assert np.allclose(res_batch[i], res_single, atol=1e-4)
            assert np.allclose(head_batch[i], head_single, atol=1e-4)


def test_direction_scale_unpaired_auc_ovr_multiclass_and_distinct2():
    rng = np.random.default_rng(7)
    centers = {
        "a": np.eye(16, dtype=np.float32)[0] * 3.0,
        "b": np.eye(16, dtype=np.float32)[1] * 3.0,
        "c": np.eye(16, dtype=np.float32)[2] * 3.0,
    }
    tr = {k: rng.normal(scale=0.3, size=(30, 16)).astype(np.float32) + c for k, c in centers.items()}
    te = {k: rng.normal(scale=0.3, size=(20, 16)).astype(np.float32) + c for k, c in centers.items()}

    scale = compute_direction_scale(tr["a"], tr["b"])
    assert 3.8 < scale < 4.7

    m_unpaired = evaluate_heldout_auc(centers["a"] - centers["b"], te["a"][:10], te["b"][:17])
    assert m_unpaired.auc > 0.99
    assert np.isnan(m_unpaired.pair_accuracy)

    ovr = compute_one_vs_rest_directions(tr)
    assert set(ovr.keys()) == {"a", "b", "c"}
    for k in ("a", "b", "c"):
        assert np.isclose(np.linalg.norm(ovr[k]["diff_in_means"]), 1.0, atol=1e-5)

    names, pw = evaluate_pairwise_matrix(tr, te, method="linear_probe")
    assert names == ["a", "b", "c"]
    assert np.isnan(pw[0, 0]) and pw[0, 1] > 0.99 and pw[1, 2] > 0.99

    acc, cls_names, cm = evaluate_multiclass_probe(tr, te)
    assert cls_names == ["a", "b", "c"]
    assert acc > 0.98
    assert cm.shape == (3, 3)

    # Simulate a severe domain-shift offset favoring class "a" on test set;
    # unsupervised_zscore should recover high accuracy without touching test labels!
    domain_shift = np.eye(16, dtype=np.float32)[0] * 1.8
    te_shifted = {k: v + domain_shift for k, v in te.items()}
    acc_raw_shift, _, _ = evaluate_multiclass_probe(tr, te_shifted, unsupervised_zscore=False)
    acc_cal_shift, _, _ = evaluate_multiclass_probe(tr, te_shifted, unsupervised_zscore=True)
    assert acc_cal_shift >= acc_raw_shift
    assert acc_cal_shift > 0.95

    assert compute_distinct_2("hello world this is completely unique text") == 1.0
    assert compute_distinct_2("bad bad bad bad bad bad bad") < 0.25
