"""Activation extraction, layer/head attribution, orthogonality analysis, and norm-preserving steering.

Designed specifically for Qwen2ForCausalLM (and Llama-like decoder architectures):
  - Residual stream: output of `model.model.layers[l]` with shape [B, T, hidden_size]
  - Per-head attention output: input to `model.model.layers[l].self_attn.o_proj`
    with shape [B, T, num_attention_heads * head_dim] -> reshaped to [B, T, H, D]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

PoolMode = Literal["last_prompt", "mean_response", "first_k_response"]
MethodName = Literal["diff_in_means", "paired_pca", "linear_probe"]
TargetSpace = Literal["residual", "head"]
ScaleMode = Literal["absolute", "relative_norm"]


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of Transformer decoder layers for Qwen2 / Llama models."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Unsupported model structure: expected `.model.layers` or `.layers`.")


class ActivationCapture:
    """Context manager that captures both residual and per-head o_proj-input activations.

    Hooks are cleanly removed on exit so zero stale hooks remain on the model.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.layers = get_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.num_heads = int(model.config.num_attention_heads)
        self.head_dim = int(model.config.hidden_size // self.num_heads)
        self.hidden_size = int(model.config.hidden_size)

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.residual: dict[int, torch.Tensor] = {}
        self.head_out: dict[int, torch.Tensor] = {}

    def _make_o_proj_pre_hook(self, layer_idx: int):
        def hook(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            # args[0] has shape [B, T, num_heads * head_dim] right before o_proj mixes heads.
            x = args[0].detach().to(dtype=torch.float32, device="cpu")
            bsz, seq_len, _ = x.shape
            self.head_out[layer_idx] = x.view(bsz, seq_len, self.num_heads, self.head_dim)

        return hook

    def _make_layer_hook(self, layer_idx: int):
        def hook(_module: nn.Module, _args, output) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            self.residual[layer_idx] = hidden.detach().to(dtype=torch.float32, device="cpu")

        return hook

    def clear(self) -> None:
        self.residual.clear()
        self.head_out.clear()

    def __enter__(self) -> ActivationCapture:
        for idx, layer in enumerate(self.layers):
            h1 = layer.self_attn.o_proj.register_forward_pre_hook(self._make_o_proj_pre_hook(idx))
            h2 = layer.register_forward_hook(self._make_layer_hook(idx))
            self._handles.extend([h1, h2])
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def pool(
        self,
        prompt_len: int,
        mode: PoolMode = "mean_response",
        first_k: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pool captured batch-size-1 activations across the chosen token span.

        Args:
            prompt_len: Number of tokens in the prompt (response starts at index `prompt_len`).
            mode:
                - "last_prompt": single token at `prompt_len - 1` (reading / appraisal position)
                - "mean_response": mean over tokens `[prompt_len:]` (full response style)
                - "first_k_response": mean over tokens `[prompt_len : prompt_len + first_k]`
        Returns:
            residual_vec: [num_layers, hidden_size]
            head_vec:     [num_layers, num_heads, head_dim]
        """
        res_list = []
        head_list = []
        for idx in range(self.num_layers):
            r = self.residual[idx][0]  # [T, D]
            h = self.head_out[idx][0]  # [T, H, d_h]
            seq_len = r.shape[0]
            if mode == "last_prompt":
                pos = max(0, min(prompt_len - 1, seq_len - 1))
                res_list.append(r[pos].numpy())
                head_list.append(h[pos].numpy())
            elif mode == "mean_response":
                start = min(prompt_len, seq_len - 1)
                res_list.append(r[start:].mean(dim=0).numpy())
                head_list.append(h[start:].mean(dim=0).numpy())
            elif mode == "first_k_response":
                start = min(prompt_len, seq_len - 1)
                end = min(seq_len, start + first_k)
                res_list.append(r[start:end].mean(dim=0).numpy())
                head_list.append(h[start:end].mean(dim=0).numpy())
            else:
                raise ValueError(f"Unknown pool mode: {mode}")
        return np.stack(res_list, axis=0), np.stack(head_list, axis=0)

    def pool_batch_last_token(
        self,
        attention_mask: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pool the exact last non-padding token for every sample in a right-padded batch [B, T].

        With right-padding in causal decoder LMs (Qwen2/Llama), positions 0..L_i-1 have identical
        RoPE indices and causal attention masks as batch_size=1.
        Returns:
            residual_batch: [B, num_layers, hidden_size]
            head_batch:     [B, num_layers, num_heads, head_dim]
        """
        # Last real token index per batch element
        last_idx = (attention_mask.long().sum(dim=1) - 1).clamp(min=0).cpu()
        bsz = int(last_idx.shape[0])
        batch_arange = torch.arange(bsz)

        res_layers = []
        head_layers = []
        for idx in range(self.num_layers):
            r = self.residual[idx]  # [B, T, D] on CPU float32
            h = self.head_out[idx]  # [B, T, H, d_h] on CPU float32
            res_layers.append(r[batch_arange, last_idx].numpy())
            head_layers.append(h[batch_arange, last_idx].numpy())

        # Stack to [B, L, D] and [B, L, H, d_h]
        return np.stack(res_layers, axis=1), np.stack(head_layers, axis=1)


def extract_last_token_batch(
    model: nn.Module,
    tokenizer,
    texts: list[str],
    device: str,
    batch_size: int = 16,
    max_length: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract last-token residual [N, L, D] and head [N, L, H, d_h] activations in right-padded batches."""
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token = tokenizer.pad_token
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    res_chunks: list[np.ndarray] = []
    head_chunks: list[np.ndarray] = []
    try:
        with ActivationCapture(model) as cap:
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                cap.clear()
                with torch.no_grad():
                    _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                r_b, h_b = cap.pool_batch_last_token(attn_mask)
                res_chunks.append(r_b)
                head_chunks.append(h_b)
    finally:
        tokenizer.padding_side = orig_padding_side
        if orig_pad_token is None:
            tokenizer.pad_token = None

    return np.concatenate(res_chunks, axis=0), np.concatenate(head_chunks, axis=0)


def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / max(norm, eps)


def compute_direction_scale(pos_train: np.ndarray, neg_train: np.ndarray) -> float:
    """Return natural L2 centroid distance ||mean(pos) - mean(neg)|| for scale-aware steering."""
    mean_diff = pos_train.mean(axis=0) - neg_train.mean(axis=0)
    return float(np.linalg.norm(mean_diff))


def compute_directions(
    pos_train: np.ndarray,
    neg_train: np.ndarray,
    c_reg: float = 0.1,
) -> dict[MethodName, np.ndarray]:
    """Estimate unit steering direction vectors from train activations [N_pos, D] & [N_neg, D].

    Computes all three standard methods side by side:
      1) diff_in_means (CAA / ITI): normalized (mean(pos) - mean(neg))
      2) paired_pca (RepE): top principal component of paired differences, sign-aligned
      3) linear_probe (ITI): L2-regularized logistic regression weight vector
    """
    mean_diff = pos_train.mean(axis=0) - neg_train.mean(axis=0)
    v_diff = _unit(mean_diff)

    # RepE Paired-Diff PCA: SVD directly on paired differences (equivalent to
    # randomly sign-flipped differences with zero mean, preserving the signal axis).
    n_pair = min(len(pos_train), len(neg_train))
    diffs = pos_train[:n_pair] - neg_train[:n_pair]  # [N_pair, D]
    _, _, vt = np.linalg.svd(diffs, full_matrices=False)
    v_pca = vt[0]
    if float(np.dot(v_pca, v_diff)) < 0:
        v_pca = -v_pca
    v_pca = _unit(v_pca)

    # L2 Linear Probe
    x_train = np.concatenate([pos_train, neg_train], axis=0)
    y_train = np.concatenate([np.ones(len(pos_train)), np.zeros(len(neg_train))])
    clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
    clf.fit(x_train, y_train)
    v_probe = _unit(clf.coef_[0])

    return {
        "diff_in_means": v_diff.astype(np.float32),
        "paired_pca": v_pca.astype(np.float32),
        "linear_probe": v_probe.astype(np.float32),
    }


@dataclass
class AxisMetrics:
    auc: float
    fisher_d: float
    pair_accuracy: float


def evaluate_heldout_auc(
    direction: np.ndarray,
    pos_test: np.ndarray,
    neg_test: np.ndarray,
) -> AxisMetrics:
    """Evaluate a learned unit direction on strictly held-out (paired or unpaired) test sets."""
    v = _unit(direction)
    s_pos = pos_test @ v
    s_neg = neg_test @ v
    scores = np.concatenate([s_pos, s_neg])
    labels = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    auc = float(roc_auc_score(labels, scores))

    # Cohen's d / Fisher separability
    pooled_std = float(np.sqrt(0.5 * (np.var(s_pos) + np.var(s_neg)) + 1e-8))
    fisher_d = float((np.mean(s_pos) - np.mean(s_neg)) / pooled_std)

    # Pairwise forced-choice accuracy when counts match (meaningful for matched pairs)
    pair_acc = float(np.mean(s_pos > s_neg)) if len(s_pos) == len(neg_test) else float("nan")
    return AxisMetrics(auc=auc, fisher_d=fisher_d, pair_accuracy=pair_acc)


def cosine_similarity_matrix(vectors: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Compute K x K cosine similarity matrix across named direction vectors."""
    names = list(vectors.keys())
    mat = np.stack([_unit(vectors[n]) for n in names], axis=0)
    return names, (mat @ mat.T)


def gram_schmidt_orthogonalize(vectors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Orthonormalize named direction vectors via modified Gram-Schmidt."""
    basis: list[np.ndarray] = []
    out: dict[str, np.ndarray] = {}
    for name, vec in vectors.items():
        v = vec.astype(np.float64).copy()
        for b in basis:
            v = v - np.dot(v, b) * b
        v = _unit(v)
        basis.append(v)
        out[name] = v.astype(np.float32)
    return out


def compute_one_vs_rest_directions(
    class_acts: dict[str, np.ndarray],
    c_reg: float = 0.1,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute One-vs-Rest directions for each class against the pool of all OTHER classes.

    Removes shared global emotionality/valence so each axis isolates what makes that specific
    emotion distinct from the other emotions .
    """
    axes = list(class_acts.keys())
    out: dict[str, dict[str, np.ndarray]] = {}
    for axis in axes:
        pos = class_acts[axis]
        neg = np.concatenate([class_acts[other] for other in axes if other != axis], axis=0)
        mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
        v_diff = _unit(mean_diff).astype(np.float32)

        x = np.concatenate([pos, neg], axis=0)
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs", class_weight="balanced")
        clf.fit(x, y)
        v_probe = _unit(clf.coef_[0]).astype(np.float32)
        out[axis] = {
            "diff_in_means": v_diff,
            "linear_probe": v_probe,
            "scale": np.array(float(np.linalg.norm(mean_diff)), dtype=np.float32),
        }
    return out


def evaluate_pairwise_matrix(
    train_acts: dict[str, np.ndarray],
    test_acts: dict[str, np.ndarray],
    method: Literal["diff_in_means", "linear_probe"] = "diff_in_means",
    c_reg: float = 0.1,
) -> tuple[list[str], np.ndarray]:
    """Compute K x K held-out pairwise ROC-AUC matrix (class i vs class j, diagonal = NaN)."""
    names = list(train_acts.keys())
    k = len(names)
    mat = np.full((k, k), np.nan, dtype=np.float32)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            dirs = compute_directions(train_acts[a], train_acts[b], c_reg=c_reg)
            m = evaluate_heldout_auc(dirs[method], test_acts[a], test_acts[b])
            mat[i, j] = m.auc
    return names, mat


def evaluate_multiclass_probe(
    train_acts: dict[str, np.ndarray],
    test_acts: dict[str, np.ndarray],
    c_reg: float = 0.1,
    unsupervised_zscore: bool = False,
) -> tuple[float, list[str], np.ndarray]:
    """Train a K-way multinomial linear probe on train_acts and evaluate on test_acts.

    When `unsupervised_zscore=True`, standardizes each class's raw decision scores across the
    unlabeled test stream (zero target labels used) to remove cross-corpus intercept shift.
    """
    names = list(train_acts.keys())
    x_tr = np.concatenate([train_acts[n] for n in names], axis=0)
    y_tr = np.concatenate([np.full(len(train_acts[n]), i) for i, n in enumerate(names)])
    x_te = np.concatenate([test_acts[n] for n in names], axis=0)
    y_te = np.concatenate([np.full(len(test_acts[n]), i) for i, n in enumerate(names)])

    # L2 normalize each hidden state for stable cross-corpus transfer
    x_tr_n = x_tr / np.maximum(np.linalg.norm(x_tr, axis=-1, keepdims=True), 1e-8)
    x_te_n = x_te / np.maximum(np.linalg.norm(x_te, axis=-1, keepdims=True), 1e-8)

    clf = LogisticRegression(C=c_reg * 10.0, max_iter=1000, solver="lbfgs")
    clf.fit(x_tr_n, y_tr)
    scores = clf.decision_function(x_te_n)  # [N_te, K]
    if unsupervised_zscore:
        scores = (scores - scores.mean(axis=0, keepdims=True)) / np.maximum(
            scores.std(axis=0, keepdims=True), 1e-8
        )
    preds = np.argmax(scores, axis=1)
    acc = float(np.mean(preds == y_te))
    cm = confusion_matrix(y_te, preds, labels=list(range(len(names))))
    return acc, names, cm


def compute_distinct_2(text: str) -> float:
    """Compute distinct-2 bigram ratio (1.0 = zero repetition; <0.45 flags degenerate loops)."""
    tokens = text.lower().split()
    if len(tokens) < 2:
        return 1.0
    bigrams = list(zip(tokens, tokens[1:]))
    return float(len(set(bigrams)) / len(bigrams))


@dataclass
class SteeringConfig:
    space: TargetSpace = "head"
    preserve_norm: bool = True
    apply_to_last_token_only: bool = False
    scale_mode: ScaleMode = "absolute"


class SteeringController:
    """Injects weighted direction vectors into Qwen2 attention heads (o_proj input) or residual stream.

    Supports two scaling modes:
      - `absolute`:      adds `alpha * vec` directly
      - `relative_norm`: normalizes `vec` to unit length and adds `alpha * ||h|| * unit(vec)`,
                         producing an identical angular rotation `arctan(alpha)` across all axes
    Guarantees exact mathematical identity when `alpha == 0.0`.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_vectors: dict[int, torch.Tensor],
        alpha: float = 0.0,
        config: SteeringConfig | None = None,
    ) -> None:
        """
        Args:
            model: Qwen2ForCausalLM (or compatible decoder LM).
            layer_vectors:
                - if space == "residual": {layer_idx: Tensor[hidden_size]}
                - if space == "head":     {layer_idx: Tensor[num_heads, head_dim]}
                  (non-selected heads can be zeros)
            alpha: scalar steering strength (0.0 => exact identity).
        """
        self.model = model
        self.layers = get_decoder_layers(model)
        self.num_heads = int(model.config.num_attention_heads)
        self.head_dim = int(model.config.hidden_size // self.num_heads)
        self.layer_vectors = layer_vectors
        self.alpha = float(alpha)
        self.config = config or SteeringConfig()
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _compute_delta(self, target: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        d = delta.to(device=target.device, dtype=target.dtype)
        if self.config.scale_mode == "relative_norm":
            # Unit-normalize non-zero direction vectors and scale proportionally to ||h||
            d_norm = d.norm(dim=-1, keepdim=True)
            unit_d = torch.where(d_norm > 1e-8, d / d_norm.clamp(min=1e-8), torch.zeros_like(d))
            h_norm = target.norm(dim=-1, keepdim=True)
            return unit_d * (h_norm * self.alpha)
        return d * self.alpha

    def _inject(self, tensor: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if self.alpha == 0.0:
            return tensor
        if self.config.apply_to_last_token_only:
            out = tensor.clone()
            orig = out[:, -1:, ...]
            shifted = orig + self._compute_delta(orig, delta)
            if self.config.preserve_norm:
                orig_norm = orig.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                new_norm = shifted.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                shifted = shifted * (orig_norm / new_norm)
            out[:, -1:, ...] = shifted
            return out

        shifted = tensor + self._compute_delta(tensor, delta)
        if self.config.preserve_norm:
            orig_norm = tensor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            new_norm = shifted.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            shifted = shifted * (orig_norm / new_norm)
        return shifted

    def _make_head_pre_hook(self, layer_idx: int):
        vec = self.layer_vectors[layer_idx]  # [H, d_h]

        def hook(_module: nn.Module, args: tuple[torch.Tensor, ...]):
            if self.alpha == 0.0:
                return args
            x = args[0]  # [B, T, H * d_h]
            bsz, seq_len, _ = x.shape
            xh = x.view(bsz, seq_len, self.num_heads, self.head_dim)
            xh_mod = self._inject(xh, vec.view(1, 1, self.num_heads, self.head_dim))
            return (xh_mod.reshape(bsz, seq_len, self.num_heads * self.head_dim), *args[1:])

        return hook

    def _make_residual_hook(self, layer_idx: int):
        vec = self.layer_vectors[layer_idx]  # [D]

        def hook(_module: nn.Module, _args, output):
            if self.alpha == 0.0:
                return output
            if isinstance(output, tuple):
                hidden = self._inject(output[0], vec.view(1, 1, -1))
                return (hidden, *output[1:])
            return self._inject(output, vec.view(1, 1, -1))

        return hook

    def __enter__(self) -> SteeringController:
        for layer_idx in self.layer_vectors:
            layer = self.layers[layer_idx]
            if self.config.space == "head":
                h = layer.self_attn.o_proj.register_forward_pre_hook(
                    self._make_head_pre_hook(layer_idx)
                )
            else:
                h = layer.register_forward_hook(self._make_residual_hook(layer_idx))
            self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
