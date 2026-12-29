"""RAG writer: title + description from confirmed facts, worded like similar products.

1. The title is a formula of confirmed facts only (Color + Material + Type). 25 Dec eval:
   the LLM's own titles added unverifiable words in 12/20 items (Qwen3.5-0.8B) and
   10/20 (Qwen3.5-2B), so titles no longer come from the LLM.
2. retrieve.py finds the 5 most similar catalog products (wording examples).
3. A small open LLM writes JSON {"description"} from CONFIRMED facts only.
4. title_check.py cuts sentences that state an unconfirmed fact; if none survive, one
   retry with feedback, then a template description. The seller never sees an unchecked claim.
5. Details the neighbors have but the seller didn't confirm (e.g. a style)
   become suggestions that show which product they came from.
"""

import json
import os
import re
from dataclasses import dataclass, field
from functools import cache

import torch

from listright.retrieve import Match
from listright.title_check import CLAIM_WORDS, Invented, _norm, check

# Writer model: decided 27 Dec (Qwen3.5-0.8B leads: 18 tok/s, clean JSON in timing tests).
# LISTRIGHT_WRITER overrides it, so the eval can compare models without code changes.
WRITER_MODEL = os.getenv("LISTRIGHT_WRITER", "Qwen/Qwen3.5-0.8B")
TITLE_MAX = 80  # eBay title limit


@dataclass
class Suggestion:
    aspect: str
    value: str
    source_item: str   # catalog item_id it came from
    source_name: str


@dataclass
class Draft:
    title: str
    description: str
    used_fallback: bool
    rejected: list[Invented] = field(default_factory=list)  # what the LLM tried to invent
    suggestions: list[Suggestion] = field(default_factory=list)


@cache
def _llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(WRITER_MODEL)
    model = AutoModelForCausalLM.from_pretrained(WRITER_MODEL, dtype=torch.bfloat16).eval()
    return model, tok


@torch.inference_mode()
def run_llm(prompt: str, max_new_tokens: int = 200) -> str:
    model, tok = _llm()
    msgs = [{"role": "user", "content": prompt}]
    try:  # Qwen3.x: turn off the "thinking" preamble
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)  # greedy = repeatable
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


UNITS = r"\b(?:inch|inches|in|ft|feet|foot|cm|mm|lb|lbs|pound|pounds|oz|pcs|pc|piece|pieces|pack|count|qt|gallon|liter|watt|watts)\b"


def wording_only(text: str, vocabulary: set[str]) -> str:
    """Remove fact words (colors, materials, claims, numbers) from an example title.

    Examples are there to teach wording; with their facts left in, the model
    copied them (it wrote "White" for a black chair because a neighbor was white).
    Everything after "with" goes too: that is where titles list parts and features
    ("with Headrest and Armrest"), and the model copied "with Headrest" for a chair
    whose headrest nobody confirmed (24 Dec), so the fact check rejected every try.
    """
    text = re.split(r"\bwith\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    terms = sorted(vocabulary | CLAIM_WORDS, key=len, reverse=True)
    pattern = r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b|\d+(?:\.\d+)?\S*"
    text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![A-Za-z])[xX×](?![A-Za-z])", " ", text)  # the "x" left from "18 x 18"
    text = re.sub(UNITS, " ", text, flags=re.IGNORECASE)  # "Inch" left from "18 Inch" (25 Dec)
    return " ".join(re.sub(r"[^\w'&]+", " ", text).split())  # drop leftover "/ - ( )" punctuation


def build_prompt(confirmed: dict[str, str], examples: list[Match], avoid: list[str] = (),
                 vocabulary: set[str] = frozenset()) -> str:
    facts = "\n".join(f"- {k}: {v}" for k, v in confirmed.items())
    cleaned = (wording_only(m.item_name, vocabulary)[:120] for m in examples)
    names = "\n".join(f"- {n}" for n in dict.fromkeys(cleaned) if len(n.split()) >= 2)  # skip near-empty ones
    prompt = (
        "Write the description of an eBay listing as a JSON object with the key \"description\".\n"
        f"The title is fixed: {fallback(confirmed)[0]}\n"
        f"Facts about the item (use ONLY these facts):\n{facts}\n"
        + (f"Titles of similar products, for wording ONLY (do not copy their facts):\n{names}\n"
           if names else "")
        + "Rules (follow them, never mention them in the text): 2-3 short sentences about the item. "
        "Leave out any brand, size, number, condition or style that is not in the facts. Output only the JSON."
    )
    if avoid:
        prompt += f"\nYour last answer used facts that are not in the list: {', '.join(avoid)}. Remove them."
    return prompt


# Words that carry no fact: "This is a model…" and "The item is a model…" say the same thing.
FILLER = {"a", "an", "the", "this", "that", "these", "it", "its", "it's", "is", "are", "was", "be", "item",
          "product", "piece", "one", "here", "there", "of", "for", "to", "and", "with", "in", "on", "as", "which",
          "can", "your", "you", "will", "very", "also", "just"}


def content_words(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", sentence.lower())) - FILLER


def copied(sentence: str, examples: list[Match], confirmed: dict[str, str]) -> list[Invented]:
    """Two-word phrases lifted from a similar product's name that the seller never confirmed.
    The sample lamp got "a cut-out design and a swing arm" from two neighbours' titles (28 Dec)."""
    names = " ".join(_norm(m.item_name) for m in examples)  # names stay apart: _norm pads with spaces
    backed = _norm(" ".join(confirmed.values()))
    words = _norm(sentence).split()
    return [Invented(f"{a} {b}", "description") for a, b in zip(words, words[1:])
            if a not in FILLER and b not in FILLER and f" {a} {b} " in names and f" {a} {b} " not in backed]


def parse_json(text: str) -> dict | None:
    """Pull the first {...} out of the model's answer (models sometimes add ```json fences)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and isinstance(d.get("description"), str) else None


def clip_title(title: str) -> str:
    title = " ".join(title.split())
    return title if len(title) <= TITLE_MAX else title[:TITLE_MAX].rsplit(" ", 1)[0]


def noun(confirmed: dict[str, str]) -> str:
    """What the item is: the seller's own words for it, else the confirmed Type, else the category."""
    return confirmed.get("Item") or confirmed.get("Type") or confirmed.get("Category", "Item")


def fallback(confirmed: dict[str, str]) -> tuple[str, str]:
    """Template title from confirmed facts only: always safe, a bit plain."""
    order = ["Brand", "Color", "Material", "Style"]
    parts = [confirmed[k] for k in order if confirmed.get(k)]
    parts += [v for k, v in confirmed.items() if k not in order + ["Item", "Type", "Category"]]
    parts.append(noun(confirmed))  # the noun goes last
    title = clip_title(" ".join(dict.fromkeys(parts)))  # dedupe, keep order
    return title, f"{title}. See photos for details."


def suggestions(confirmed: dict[str, str], examples: list[Match], vocabulary: set[str]) -> list[Suggestion]:
    """Neighbor details the seller hasn't confirmed, each with its source product.

    Only values that are allowed listing values are suggested: catalog text like
    "Pu Leather / Pvc / Nylon Base" is dropped, so a suggestion is always one click to accept.
    """
    allowed = {v.lower(): v for v in vocabulary}
    seen, out = set(), []
    for m in examples:
        for aspect, raw in (("Color", m.color), ("Material", m.material), ("Style", m.style)):
            value = allowed.get(raw.strip().lower()) if raw else None
            if value and aspect not in confirmed and (aspect, value) not in seen:
                seen.add((aspect, value))
                out.append(Suggestion(aspect, value, m.item_id, m.item_name[:80]))
    return out


def write(confirmed: dict[str, str], examples: list[Match], vocabulary: set[str],
          llm=run_llm) -> Draft:
    """Formula title; LLM description with every sentence fact-checked.
    used_fallback: no LLM sentence survived two tries, so the description is the template.
    """
    title, plain = fallback(confirmed)
    rejected: list[Invented] = []
    avoid: list[str] = []
    for _ in range(2):  # first try + one retry with feedback
        parsed = parse_json(llm(build_prompt(confirmed, examples, avoid, vocabulary)))
        if not parsed:
            continue
        kept, cut_now, said = [], [], set()
        for sentence in re.split(r"(?<=[.!?])\s+", parsed["description"].strip()):
            cut = check("", sentence, confirmed, vocabulary) + copied(sentence, examples, confirmed)
            cut_now += cut
            words = content_words(sentence)
            # The small model repeats itself, word for word (27 Dec) or with new filler (28 Dec):
            # a sentence with no content word that wasn't already said adds nothing.
            if sentence and not cut and not words <= said:
                said |= words
                kept.append(sentence)
        rejected += cut_now
        if kept:
            return Draft(title, " ".join(kept), False, rejected, suggestions(confirmed, examples, vocabulary))
        avoid = sorted({p.term for p in cut_now})
    return Draft(title, plain, True, rejected, suggestions(confirmed, examples, vocabulary))
