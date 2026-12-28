"""Reject titles/descriptions that state facts the seller didn't confirm.

The writer LLM is only allowed to use confirmed facts. Models still slip:
in timing tests Qwen3.5-2B added "Vintage" to a title nobody said was vintage.
This check is deliberately simple and explainable: a "fact term" is any known
listing value (every allowed color, material, style... plus claim words like
"vintage" or "new") and any number. Each fact term in the text must be backed
by a confirmed fact; anything else is reported as invented.
"""

import re
from dataclasses import dataclass

# Words that make a claim about condition, origin or value. Never allowed unless confirmed.
CLAIM_WORDS = {
    "new", "brand new", "unused", "like new", "vintage", "antique", "retro", "handmade",
    "hand made", "authentic", "genuine", "original", "rare", "limited edition", "luxury",
    "designer", "solid wood", "real leather", "set of", "pair",
    "renewed", "refurbished", "certified", "bifma", "warranty", "amazon",
}
# Words that claim how the item works or holds up. A photo can't confirm them, so they are
# blocked unless the seller confirms them. Picked from eBay's own "Features" values
# (Adjustable Seat Height, Swivel, Tilt Control...) after the 0.8B writer described a plain
# photo as having "adjustable height and tilt". Visible parts (headrest, armrest, cushion) stay allowed.
FEATURE_WORDS = {
    "adjustable", "adjustment", "removable", "detachable", "swivel", "swiveling", "tilt", "tilting",
    "recline", "reclining", "reclinable", "recliner", "rocking", "rolling", "foldable", "folding",
    "stackable", "stacking", "extendable", "convertible", "reversible", "washable", "waterproof",
    "water resistant", "stain resistant", "dishwasher safe", "microwave safe", "hypoallergenic",
    "dimmable", "dimmer", "bluetooth", "rechargeable", "cordless", "lockable", "magnetic", "inflatable",
    "lumbar", "massage", "ergonomic", "durable", "sturdy", "premium", "high quality",
}
# Words that claim who or where the item is for. The 0.8B writer called a confirmed "Office Chair"
# "perfect for your gaming setup" (23 Dec): a buyer could read that as a gaming chair. Same rule:
# allowed only when the seller confirmed it.
USE_WORDS = {
    "gaming", "gamer", "racing", "executive", "outdoor", "outdoors", "patio", "garden", "kids",
    "children", "nursery", "commercial", "professional",
}
# Size, weight and fit: a photo has no scale. The 0.8B writer called a full-size gaming chair
# "compact and lightweight ... fits well in small rooms" (27 Dec).
SIZE_WORDS = {
    "compact", "lightweight", "light weight", "heavy", "heavy duty", "oversized", "spacious", "space saving",
    "small", "smaller", "large", "larger", "big", "huge", "tiny", "petite", "wide", "tall", "portable",
}
CLAIM_WORDS |= FEATURE_WORDS | USE_WORDS | SIZE_WORDS
# What the item IS is a fact too: the model once called a confirmed chair a "Gaming Desk".
# "Desk chair" and "seat cushion" are fine, so the rule is: the text must name the
# confirmed object; naming only some other object is an invented fact.
OBJECT_WORDS = {
    "chair", "sofa", "couch", "loveseat", "rug", "carpet", "table", "desk", "lamp", "stool",
    "pillow", "jar", "vase", "planter", "pot", "ottoman", "bench", "cabinet",
    "shelf", "bed", "mirror", "print", "painting", "poster",
    "furniture",  # an X-wing model in "Desk & Shelf Models" was called "a versatile piece of furniture" (28 Dec)
}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Invented:
    term: str       # what the text claims
    where: str      # "title" or "description"


def _norm(s: str) -> str:
    # Keep "." only inside numbers (2.5), so "vintage." still matches "vintage".
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s.lower())
    return " " + re.sub(r"[^a-z0-9.]+", " ", s).strip() + " "


def _contains(text: str, term: str) -> bool:
    return f" {term} " in text


def check(title: str, description: str, confirmed: dict[str, str], vocabulary: set[str]) -> list[Invented]:
    """Return invented facts; [] means the text only uses confirmed facts.

    confirmed: aspect -> value the seller accepted, e.g. {"Color": "Black", "Type": "Office Chair"}
    vocabulary: every value that could be a fact (all allowed values of all aspects).
    """
    backed = _norm(" ".join(confirmed.values()))
    # Under 3 letters after normalizing is not a fact word: "A++" (an energy class) became "a"
    # and cut every description sentence with the article "a" (25 Dec).
    terms = {n for n in (_norm(t).strip() for t in vocabulary | CLAIM_WORDS) if len(n) >= 3} - OBJECT_WORDS
    # Longest first, so "brand new" is judged as one claim, not as "new".
    terms = sorted(terms, key=len, reverse=True)
    problems = []
    own_objects = {w for w in OBJECT_WORDS if _contains(backed, w)}
    for where, text in (("title", title), ("description", description)):
        t = _norm(text)
        named = {w for w in OBJECT_WORDS if _contains(t, w) or _contains(t, w + "s")}
        if own_objects and named and not named & own_objects:  # skip if the item has no object word (e.g. "Wall Art")
            problems += [Invented(w, where) for w in sorted(named)]
        elif where == "title" and named & own_objects:
            # In a title, another object is only fine right before the item's own ("Desk Chair").
            # "Office Chair Essentials Desk" (24 Dec) reads as if a desk comes with it.
            words = t.split()
            for i, w in enumerate(words):
                w = w[:-1] if w.endswith("s") and w[:-1] in OBJECT_WORDS else w
                after = words[i + 1].removesuffix("s") if i + 1 < len(words) else ""
                if w in OBJECT_WORDS and w not in own_objects and after not in own_objects:
                    problems.append(Invented(w, where))
        for term in terms:
            for form in (term + "s", term):  # "desks" is the same claim as "desk"
                if _contains(t, form):
                    if not _contains(backed, term):
                        problems.append(Invented(term, where))
                    t = t.replace(f" {form} ", " ")  # consume, so sub-terms aren't double counted
        for num in NUMBER.findall(t):
            if not _contains(backed, num):
                problems.append(Invented(num, where))
    return problems
