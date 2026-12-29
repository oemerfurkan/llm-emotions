"""Unit tests for ActivationCapture, direction estimation, orthogonality, and SteeringController."""

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from llm_emotions.mechanisms.extractor import (
    ActivationCapture,
    SteeringConfig,
    SteeringController,
    compute_directions,
    cosine_similarity_matrix,
    evaluate_heldout_auc,
    gram_schmidt_orthogonalize,
)


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_activation_capture_shapes_and_cleanup():
    model = _tiny_qwen2()
    ids = torch.randint(0, 256, (1, 12))

    with ActivationCapture(model) as cap:
        with torch.no_grad():
            _ = model(ids)
        res_mean, head_mean = cap.pool(prompt_len=6, mode="mean_response")
        res_last, head_last = cap.pool(prompt_len=6, mode="last_prompt")

    assert res_mean.shape == (2, 64)
    assert head_mean.shape == (2, 4, 16)
    assert res_last.shape == (2, 64)
    assert head_last.shape == (2, 4, 16)
    # Verify zero leaked hooks after exiting context manager
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer.self_attn.o_proj._forward_pre_hooks) == 0


def test_steering_zero_alpha_is_exact_identity():
    model = _tiny_qwen2()
    ids = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        base_logits = model(ids).logits

    head_vecs = {1: torch.randn(4, 16)}
    with SteeringController(model, head_vecs, alpha=0.0, config=SteeringConfig(space="head")):
        with torch.no_grad():
            zero_logits = model(ids).logits

    assert torch.allclose(base_logits, zero_logits, atol=0.0, rtol=0.0)


def test_steering_head_preserves_norm_and_changes_logits():
    model = _tiny_qwen2()
    ids = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        base_logits = model(ids).logits

    head_vecs = {1: torch.randn(4, 16)}
    # Check norm preservation directly on _inject
    ctrl = SteeringController(model, head_vecs, alpha=2.5, config=SteeringConfig(space="head", preserve_norm=True))
    x = torch.randn(1, 10, 4, 16)
    y = ctrl._inject(x, head_vecs[1].view(1, 1, 4, 16))
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)

    with ctrl:
        with torch.no_grad():
            steered_logits = model(ids).logits
    assert not torch.allclose(base_logits, steered_logits)


def test_steering_relative_norm_is_scale_invariant_and_preserves_norm():
    model = _tiny_qwen2()
    ids = torch.randint(0, 256, (1, 10))
    raw_vec = torch.randn(64)

    cfg = SteeringConfig(space="residual", preserve_norm=True, scale_mode="relative_norm")
    with SteeringController(model, {1: raw_vec}, alpha=0.08, config=cfg):
        with torch.no_grad():
            logits_1x = model(ids).logits

    # Scaling the input vector by 10x must produce IDENTICAL logits in relative_norm mode
    with SteeringController(model, {1: raw_vec * 10.0}, alpha=0.08, config=cfg):
        with torch.no_grad():
            logits_10x = model(ids).logits

    assert torch.allclose(logits_1x, logits_10x, atol=1e-5)

    # Check exact norm preservation on _inject
    ctrl = SteeringController(model, {1: raw_vec}, alpha=0.12, config=cfg)
    x = torch.randn(2, 6, 64)
    y = ctrl._inject(x, raw_vec.view(1, 1, 64))
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_directions_auc_and_orthogonality():
    rng = np.random.default_rng(0)
    true_dir = rng.normal(size=32)
    true_dir /= np.linalg.norm(true_dir)

    base = rng.normal(scale=0.5, size=(40, 32))
    pos = base + 1.5 * true_dir
    neg = base - 1.5 * true_dir

    dirs = compute_directions(pos[:30], neg[:30])
    for name, vec in dirs.items():
        m = evaluate_heldout_auc(vec, pos[30:], neg[30:])
        assert m.auc > 0.95, f"{name} failed held-out AUC: {m.auc}"
        assert m.pair_accuracy == 1.0

    # Gram-Schmidt orthogonality check
    v1 = rng.normal(size=32)
    v2 = v1 * 0.8 + rng.normal(scale=0.3, size=32)
    ortho = gram_schmidt_orthogonalize({"a": v1, "b": v2})
    _, cos = cosine_similarity_matrix(ortho)
    assert abs(cos[0, 1]) < 1e-5
