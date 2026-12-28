"""Pick listing details (category, color, material...) ONLY from allowed values.

How: SigLIP puts images and text in the same vector space. For one aspect we
embed a short prompt per allowed value ("a photo of a black chair"), compare
each to the photo's vector, and take the best. If the best barely beats the
runner-up (small top-1 vs top-2 margin) we return None: "not sure" beats a guess.
The output can never be a value outside the list, by construction.

Category and color now use a trained version (scripts/selective_experiment.py,
results in docs/results.md, 24 Dec): zero-shot scores plus a linear correction
learned from ~2,600-3,800 labelled catalog photos, turned into probabilities.
It answers only when the top probability clears a threshold chosen so that at
most 10% of answers are wrong (with 90% confidence), and when it doesn't, it
offers a conformal set: the short list that held the right value ~94% of the
time on held-out products.

Three levels (27 Dec): sure (filled in, at most 1 in 10 wrong), likely (pre-filled
with a "Check" stamp, at most 1 in 4 wrong among sure + likely), not sure (asks).
Type is trained the same way from labels read off product names ("... Office Chair");
those labels are weak, so Type is never "sure", only "likely" at best. Material and
Style are not guessed (measured too weak, docs/results.md).
"""

from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from listright.embed import embed_images, embed_texts
from listright.selective import softmax

PICKERS = Path(__file__).resolve().parents[1] / "models" / "pickers.npz"

# Category on ABO sample_200 (22 Dec): margin 0 -> 93.0% right, always answers;
# 0.01 -> answers 88%, 97.2% right. Re-tune on the 50 real eval photos (28 Dec).
MIN_MARGIN = 0.01

CATEGORY_WORDS = {
    "CHAIR": "chair", "SOFA": "sofa", "RUG": "rug", "TABLE": "table", "WALL_ART": "framed wall art",
    "LAMP": "lamp", "PLANTER": "plant pot", "JAR": "jar", "STOOL_SEATING": "stool", "PILLOW": "throw pillow",
}
# Prompt per aspect: SigLIP matches whole captions better than bare words.
TEMPLATES = {
    "Color": "a photo of a {value} {thing}",
    "Material": "a photo of a {thing} made of {value}",
}
DEFAULT_TEMPLATE = "a photo of a {thing}, {value}"


@dataclass
class Pick:
    value: str | None   # None = not sure
    score: float        # cosine similarity of the best value
    margin: float       # best minus runner-up
    runner_up: str | None
    guess: str | None = None  # the best value even when not sure, so the seller sees "Black or White?"
    options: list[str] = field(default_factory=list)  # short list to offer when not sure, likeliest first
    likely: str | None = None  # not sure, but likely enough to pre-fill for the seller to check


def choose(image_vec: np.ndarray, value_vecs: np.ndarray, values: list[str],
           min_margin: float = MIN_MARGIN, likely_margin: float | None = None) -> Pick:
    """Pure decision step: best allowed value, or None if the margin is too small
    (then `likely` holds it if the margin clears likely_margin)."""
    sims = value_vecs @ image_vec
    order = np.argsort(sims)[::-1]
    best = int(order[0])
    if len(values) == 1:
        return Pick(values[0], float(sims[best]), float("inf"), None, values[0])
    second = int(order[1])
    margin = float(sims[best] - sims[second])
    sure = margin >= min_margin
    likely = values[best] if not sure and likely_margin is not None and margin >= likely_margin else None
    return Pick(values[best] if sure else None, float(sims[best]), margin, values[second],
                values[best], [values[best], values[second]], likely)


@cache
def _pickers() -> dict | None:
    if not PICKERS.exists():
        return None
    with np.load(PICKERS) as d:
        return {k: d[k] for k in d.files}


def choose_trained(image_vec: np.ndarray, value_vecs: np.ndarray, values: list[str], task: str,
                   never_sure: bool = False) -> Pick | None:
    """Trained decision for task "category", "color" or "type_<CATEGORY>"; None if no trained
    file matches these values (then the caller falls back to the margin rule).
    never_sure: the best it can say is "likely" (Type, whose labels are weak)."""
    p = _pickers()
    if p is None or f"{task}_values" not in p or list(p[f"{task}_values"]) != values:
        return None
    logits = float(p[f"{task}_zs_temperature"]) * (value_vecs @ image_vec) + image_vec @ p[f"{task}_w"]
    probs = softmax(logits[None, :], float(p[f"{task}_temperature"]))[0]
    order = np.argsort(-probs)
    best, second = int(order[0]), int(order[1])
    # Conformal set: every value whose 1 - p is within the calibrated cut-off.
    options = [values[i] for i in order if 1 - probs[i] <= float(p[f"{task}_q"])] or [values[best]]
    sure = probs[best] >= float(p[f"{task}_threshold"])
    likely_cut = float(p[f"{task}_threshold_likely"]) if f"{task}_threshold_likely" in p else float("inf")
    likely = values[best] if (sure and never_sure) or (not sure and probs[best] >= likely_cut) else None
    sure = sure and not never_sure
    return Pick(values[best] if sure else None, float(probs[best]), float(probs[best] - probs[second]),
                values[second], values[best], options, likely)


def prompts(aspect: str, values: list[str], thing: str) -> list[str]:
    template = TEMPLATES.get(aspect, DEFAULT_TEMPLATE)
    return [template.format(value=v.lower(), thing=thing) for v in values]


MAX_VALUES = 300  # longer value lists are offered without a guess (pipeline.details_for)


@lru_cache(maxsize=64)  # at most MAX_VALUES x 768 floats (~1 MB) each
def text_vectors(texts: tuple[str, ...]) -> np.ndarray:
    """embed_texts, remembered: a category's value prompts are the same for every photo."""
    assert len(texts) <= MAX_VALUES, "callers skip guessing for longer lists"
    return embed_texts(list(texts))


def pick_category(image_vec: np.ndarray, min_margin: float = MIN_MARGIN) -> Pick:
    names = list(CATEGORY_WORDS)
    vecs = embed_texts([f"a photo of a {CATEGORY_WORDS[c]}" for c in names])
    return choose_trained(image_vec, vecs, names, "category") or choose(image_vec, vecs, names, min_margin)


def pick_aspect(image_vec: np.ndarray, category: str, aspect: str, values: list[str],
                min_margin: float = MIN_MARGIN) -> Pick:
    if not values:
        return Pick(None, 0.0, 0.0, None)  # free-text aspect: nothing allowed to pick from
    vecs = text_vectors(tuple(prompts(aspect, values, CATEGORY_WORDS.get(category, "item"))))
    if aspect == "Color":
        pick = choose_trained(image_vec, vecs, values, "color") or choose(image_vec, vecs, values, min_margin)
        if pick.value is None and "Multicolor" in values and "Multicolor" not in pick.options:
            pick.options = [*pick.options[:2], "Multicolor"]  # two-tone items: one tap, not a hunt in "Other"
        return pick
    if aspect == "Type" and len(values) > 1:
        p = _pickers() or {}
        return (choose_trained(image_vec, vecs, values, f"type_{category}", never_sure=True)
                or choose(image_vec, vecs, values, float("inf"), p.get("type_margin_likely")))
    return choose(image_vec, vecs, values, min_margin)


def image_vector(pil_image) -> np.ndarray:
    return embed_images([pil_image])[0]
