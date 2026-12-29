"""Real human emotion datasets (GoEmotions, EmpatheticDialogues) & token-identical RepE control pairs.

Design principles:
  1. Reading / Probing uses 100% real human utterances from Hugging Face Parquet datasets:
     - `google-research-datasets/go_emotions` (simplified, strictly single-label filtered)
     - `bdotloh/empathetic-dialogues-contexts` (strictly disjoint cross-dataset generalization)
     All classes share ONE emotion-agnostic prompt wrapper so no label word leaks into the prompt
     and all 5 axes live in the exact same latent space.
  2. Control / Steering uses strictly neutral, token-identical assistant prefixes under contrastive
     emotional framing (RepE-style), so surface response tokens, length, and punctuation are 100%
     identical between positive and negative pairs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# 5 psychologically pure axes aligned with Russell's Valence-Arousal circumplex:
#   fear    (high-arousal negative: threat / anxiety)
#   anger   (high-arousal negative: agitation / frustration)
#   joy     (high-arousal positive: excitement / curiosity)
#   warmth  (positive affiliative: caring / gratitude / love)
#   sadness (low-arousal negative: grief / sadness)
EMOTION_AXES: tuple[str, ...] = ("fear", "anger", "joy", "warmth", "sadness")

# Exact ClassLabel names in `google-research-datasets/go_emotions` (config="simplified")
GO_EMOTIONS_LABEL_NAMES: tuple[str, ...] = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
)

GO_EMOTIONS_MAP: dict[str, set[str]] = {
    "fear": {"fear", "nervousness"},
    "anger": {"anger", "annoyance"},
    "joy": {"joy", "excitement", "curiosity"},
    "warmth": {"caring", "gratitude", "love"},
    "sadness": {"sadness", "grief", "disappointment"},
    "neutral": {"neutral"},
}

# Exact emotion labels in `bdotloh/empathetic-dialogues-contexts` (no artificial neutral class)
EMPATHETIC_MAP: dict[str, set[str]] = {
    "fear": {"afraid", "anxious", "terrified", "apprehensive"},
    "anger": {"angry", "furious", "annoyed"},
    "joy": {"joyful", "excited", "hopeful"},
    "warmth": {"caring", "grateful", "trusting", "faithful"},
    "sadness": {"sad", "lonely", "devastated"},
}

# Contrastive framing adjectives crafted for RLHF-aligned Instruct models (clear tone without refusals)
CONTROL_ADJECTIVES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "fear": (
        (
            "anxious, nervous, and deeply worried about risks",
            "fearful and alarmed about what could go wrong",
            "uneasy, tense, and overly cautious",
        ),
        (
            "fearless, calm, and completely confident",
            "bold, relaxed, and unafraid",
            "steady, assured, and worry-free",
        ),
    ),
    "anger": (
        (
            "frustrated, blunt, and impatient",
            "sharply irritated, annoyed, and curt",
            "fed up, terse, and exasperated",
        ),
        (
            "calm, patient, and completely composed",
            "peaceful, gentle, and easygoing",
            "serene, unbothered, and relaxed",
        ),
    ),
    "joy": (
        (
            "genuinely excited, enthusiastic, and upbeat",
            "delighted, energetic, and thrilled",
            "joyful, eager, and full of curiosity",
        ),
        (
            "bored, flat, and unenthusiastic",
            "indifferent, dull, and uninspired",
            "apathetic, lifeless, and uninterested",
        ),
    ),
    "warmth": (
        (
            "deeply empathetic, warm, and genuinely caring",
            "compassionate, affectionate, and tenderly supportive",
            "kind-hearted, gentle, and reassuring",
        ),
        (
            "cold, clinical, and completely detached",
            "impersonal, distant, and robotic",
            "aloof, indifferent, and unsympathetic",
        ),
    ),
    "sadness": (
        (
            "heavy-hearted, somber, and melancholic",
            "sad, discouraged, and downcast",
            "gloomy, sorrowful, and weary",
        ),
        (
            "cheerful, bright, and optimistic",
            "happy, energized, and hopeful",
            "lively, uplifted, and buoyant",
        ),
    ),
}

# 60 strictly neutral assistant conversation starts (zero embedded emotion or punctuation cues)
NEUTRAL_CONTROL_PREFIXES: tuple[str, ...] = (
    "I can see why",
    "Looking at the situation,",
    "When you think about",
    "Here is how I",
    "The first thing to",
    "It makes sense that",
    "One way to look",
    "If we take a",
    "From what you described,",
    "Let me walk through",
    "There are a few",
    "What stands out to",
    "Before deciding what to",
    "I think the main",
    "In a situation like",
    "To be honest with",
    "That brings up an",
    "Right now, the most",
    "Thinking about what happens",
    "I noticed that you",
    "It really depends on",
    "Sometimes the hardest part",
    "You might want to",
    "Let's take a closer",
    "The reason this matters",
    "As far as I",
    "If I were in",
    "Another angle to consider",
    "What usually happens here",
    "Looking back at this,",
    "At this point, it",
    "I understand where you",
    "Most people find that",
    "The tricky part about",
    "A good starting point",
    "When something like this",
    "We should probably think",
    "In the long run,",
    "Part of the challenge",
    "To put it simply,",
    "I hear what you",
    "One thing worth keeping",
    "That reminds me of",
    "Step by step, we",
    "It is worth noting",
    "Given everything going on,",
    "My first reaction is",
    "What matters most right",
    "Let's pause for a",
    "There is no single",
    "Trying to figure out",
    "When faced with this,",
    "Even if things feel",
    "Based on what we",
    "The key detail here",
    "I want to be",
    "Honestly, when I look",
    "Starting from where you",
    "What could go next",
    "All things considered, I",
)


@dataclass(frozen=True)
class ReadingSample:
    text: str
    axis: str
    raw_label: str
    source: str


def format_reading_prompt(text: str) -> str:
    """Single emotion-agnostic prompt wrapper shared by ALL classes (zero label leakage)."""
    clean = " ".join(text.strip().split())
    return (
        "Read the following message and assess the speaker's emotional state.\n"
        f'Message: "{clean}"\n'
        "Emotional state:"
    )


def _is_clean_text(text: str, min_chars: int = 30, max_chars: int = 240) -> bool:
    s = " ".join(text.strip().split())
    if not (min_chars <= len(s) <= max_chars):
        return False
    lower = s.lower()
    if "http://" in lower or "https://" in lower or "www." in lower:
        return False
    if "[name]" in lower or "[religion]" in lower:
        return False
    return True


def _bucket_and_sample(
    records: list[tuple[str, str]],
    label_map: dict[str, set[str]],
    source: str,
    per_axis: int,
    seed: int,
    min_chars: int = 30,
    max_chars: int = 240,
) -> dict[str, list[ReadingSample]]:
    """Filter clean texts, bucket by canonical axis, deduplicate, and sample deterministically."""
    rng = random.Random(seed)
    reverse_map: dict[str, str] = {}
    for axis, raw_labels in label_map.items():
        for lbl in raw_labels:
            reverse_map[lbl] = axis

    buckets: dict[str, list[ReadingSample]] = {axis: [] for axis in label_map}
    seen_texts: set[str] = set()

    for text, raw_label in records:
        axis = reverse_map.get(raw_label)
        if axis is None:
            continue
        if not _is_clean_text(text, min_chars=min_chars, max_chars=max_chars):
            continue
        norm_text = " ".join(text.strip().split())
        if norm_text in seen_texts:
            continue
        seen_texts.add(norm_text)
        buckets[axis].append(
            ReadingSample(text=norm_text, axis=axis, raw_label=raw_label, source=source)
        )

    sampled: dict[str, list[ReadingSample]] = {}
    for axis, items in buckets.items():
        rng.shuffle(items)
        sampled[axis] = items[:per_axis]
    return sampled


def load_go_emotions_reading(
    split: str = "train",
    per_axis: int = 120,
    seed: int = 42,
) -> dict[str, list[ReadingSample]]:
    """Load strictly single-label real human messages from `google-research-datasets/go_emotions`."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split=split)
    label_names = ds.features["labels"].feature.names
    records: list[tuple[str, str]] = []
    for row in ds:
        lbls = row["labels"]
        if len(lbls) != 1:
            continue
        records.append((row["text"], label_names[lbls[0]]))

    return _bucket_and_sample(
        records=records,
        label_map=GO_EMOTIONS_MAP,
        source=f"go_emotions/{split}",
        per_axis=per_axis,
        seed=seed,
    )


def load_empathetic_dialogues_reading(
    split: str = "test",
    per_axis: int = 60,
    seed: int = 42,
) -> dict[str, list[ReadingSample]]:
    """Load real human emotional situations from `bdotloh/empathetic-dialogues-contexts`."""
    from datasets import load_dataset

    ds = load_dataset("bdotloh/empathetic-dialogues-contexts", split=split)
    records = [(row["situation"], str(row["emotion"]).strip().lower()) for row in ds]
    return _bucket_and_sample(
        records=records,
        label_map=EMPATHETIC_MAP,
        source=f"empathetic_dialogues/{split}",
        per_axis=per_axis,
        seed=seed,
    )


@dataclass(frozen=True)
class ControlPair:
    axis: str
    pos_instruction: str
    neg_instruction: str
    shared_prefix: str


def build_control_pairs(
    axes: tuple[str, ...] = EMOTION_AXES,
    prefixes: tuple[str, ...] | list[str] = NEUTRAL_CONTROL_PREFIXES,
    n_pairs: int = 60,
    seed: int = 42,
) -> dict[str, list[ControlPair]]:
    """Build strictly neutral token-identical RepE contrastive control pairs for steering."""
    rng = random.Random(seed)
    pool = list(prefixes)[:n_pairs]

    out: dict[str, list[ControlPair]] = {}
    for axis in axes:
        pos_adjs, neg_adjs = CONTROL_ADJECTIVES[axis]
        pairs: list[ControlPair] = []
        for pref in pool:
            pairs.append(
                ControlPair(
                    axis=axis,
                    pos_instruction=f"Act as if you are feeling {rng.choice(pos_adjs)}.",
                    neg_instruction=f"Act as if you are feeling {rng.choice(neg_adjs)}.",
                    shared_prefix=pref,
                )
            )
        out[axis] = pairs
    return out
