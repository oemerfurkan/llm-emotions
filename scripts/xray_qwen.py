#!/usr/bin/env python3
"""Live X-Ray of Qwen2.5-1.5B-Instruct internals on Apple M3 MPS / CUDA / CPU.

Prints exact tensor shapes at q_proj, k_proj, v_proj, o_proj (pre-mix heads),
layer residual outputs, DynamicCache KV shapes, and first-token Shannon entropy.
"""

from __future__ import annotations

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    device = pick_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    print(f"Loading {MODEL_ID} on device={device}, dtype={dtype}...")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()

    cfg = model.config
    print("\n=== MODEL CONFIG ===")
    print(
        f"layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size}, "
        f"Q_heads={cfg.num_attention_heads}, KV_heads={cfg.num_key_value_heads}, "
        f"head_dim={cfg.hidden_size // cfg.num_attention_heads}, vocab={cfg.vocab_size}"
    )

    # Hook layer 0 to inspect exact shapes during Prefill.
    # IMPORTANT: PyTorch forward hooks that return non-None REPLACE the module output!
    # Always return None from read-only inspection hooks.
    layer0 = model.model.layers[0]
    seen: dict[str, tuple[int, ...]] = {}

    def record_out(name: str):
        def _hook(_m, _a, o):
            t = o[0] if isinstance(o, tuple) else o
            seen.setdefault(name, tuple(t.shape))
            return None
        return _hook

    def record_in(name: str):
        def _hook(_m, a):
            seen.setdefault(name, tuple(a[0].shape))
            return None
        return _hook

    handles = [
        layer0.self_attn.q_proj.register_forward_hook(record_out("q_proj_out")),
        layer0.self_attn.k_proj.register_forward_hook(record_out("k_proj_out")),
        layer0.self_attn.v_proj.register_forward_hook(record_out("v_proj_out")),
        layer0.self_attn.o_proj.register_forward_pre_hook(record_in("o_proj_in (12*128)")),
        layer0.register_forward_hook(record_out("layer0_residual_out")),
    ]

    messages = [{"role": "user", "content": "Explain how PostgreSQL indexes work in two sentences."}]
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt_text, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model(**inputs, use_cache=True)

    for h in handles:
        h.remove()

    print(f"\n=== PREFILL X-RAY (prompt_tokens={inputs['input_ids'].shape[1]}) ===")
    for k, v in seen.items():
        print(f"  {k:22s}: {v}")

    cache = out.past_key_values
    if hasattr(cache, "layers") and len(cache.layers) > 0:
        print(f"  DynamicCache[0].K     : {tuple(cache.layers[0].keys.shape)}")
        print(f"  DynamicCache[0].V     : {tuple(cache.layers[0].values.shape)}")
    elif hasattr(cache, "key_cache"):
        print(f"  DynamicCache[0].K     : {tuple(cache.key_cache[0].shape)}")
        print(f"  DynamicCache[0].V     : {tuple(cache.value_cache[0].shape)}")
    else:
        print(f"  KV cache[0].K         : {tuple(cache[0][0].shape)}")

    # Compute Shannon entropy of the first generated token distribution
    logits = out.logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
    top5_p, top5_id = torch.topk(probs, 5)
    print(f"\n=== FIRST TOKEN DISTRIBUTION ===")
    print(f"  Shannon Entropy H(p)  : {entropy:.3f} nats")
    for p, tid in zip(top5_p.tolist(), top5_id.tolist()):
        print(f"    {p*100:5.1f}%  {tok.decode([tid])!r}")


if __name__ == "__main__":
    main()
