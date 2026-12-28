"""Writer eval: how often the LLM's own title survives the fact check, and how clean it is.

For 2 catalog products per category (seed 42), the "confirmed" facts are what a seller
would confirm: the category, plus the product's own color and material when they are
exact eBay values. Retrieval uses the product's stored vector and leaves the product out,
so it can't copy its own name.

Per item it records: fallback (template used), what the fact check rejected, repeated
description sentences, and "extra" title words that are not confirmed facts (e.g. a
leftover brand word like "Essentials").

    python -m scripts.writer_eval            # -> data/eval/writer_eval_<model>.csv + summary
    LISTRIGHT_WRITER=Qwen/Qwen3.5-2B python -m scripts.writer_eval   # compare another writer
"""
import csv
import random
import re
import sys
import time
from pathlib import Path

from listright.pipeline import choices, write_title
from listright.retrieve import load_catalog, similar
from listright.write_listing import WRITER_MODEL

OUT = Path(f"data/eval/writer_eval_{WRITER_MODEL.split('/')[-1]}.csv")  # one file per writer model
PER_CATEGORY = 2
FILLER = {"a", "an", "and", "for", "the", "with", "of", "in", "to", "&"}


def extra_words(title: str, confirmed: dict[str, str]) -> list[str]:
    known = {w.lower() for v in confirmed.values() for w in re.findall(r"[A-Za-z]+", v)}
    return [w for w in re.findall(r"[A-Za-z]+", title) if w.lower() not in known | FILLER]


def repeats(description: str) -> int:
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", description) if s.strip()]
    return len(sentences) - len(set(sentences))


def main(per_category: int = PER_CATEGORY) -> None:
    rows, vectors = load_catalog()
    allowed = choices()
    rng = random.Random(42)
    picks = []
    for cat in sorted(allowed):
        idx = [i for i, r in enumerate(rows) if r["product_type"] == cat]
        picks += rng.sample(idx, min(per_category, len(idx)))

    results = []
    for i in picks:
        r, cat = rows[i], rows[i]["product_type"]
        details = {a: r[f] for a, f in (("Color", "color"), ("Material", "material"))
                   if r[f] in allowed[cat].get(a, [])}
        matches = similar(vectors[i], 5, cat, exclude_item=r["item_id"])
        t0 = time.perf_counter()
        d = write_title(cat, details, matches)
        confirmed = {"Category": cat.replace("_", " ").title()} | details
        results.append({
            "item_id": r["item_id"], "category": cat, "confirmed": "; ".join(f"{k}={v}" for k, v in confirmed.items()),
            "title": d.title, "fallback": d.used_fallback, "rejected": "; ".join(p.term for p in d.rejected),
            "extra_title_words": " ".join(extra_words(d.title, confirmed)), "repeated_sentences": repeats(d.description),
            "seconds": round(time.perf_counter() - t0, 1), "description": d.description,
        })
        print(f"{cat:14} fallback={d.used_fallback!s:5} {d.title!r}  rejected={results[-1]['rejected'] or '-'}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    n = len(results)
    print(f"\n{n} items | LLM description kept: {sum(not x['fallback'] for x in results)}/{n}"
          f" | with extra title words: {sum(bool(x['extra_title_words']) for x in results)}/{n}"
          f" | with repeated sentences: {sum(x['repeated_sentences'] > 0 for x in results)}/{n}"
          f" | avg {sum(x['seconds'] for x in results) / n:.1f} s/item -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else PER_CATEGORY)
