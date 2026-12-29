"""The whole flow: photo + tap -> cut-out -> checks -> details -> similar items -> title.

Usage: python -m listright.pipeline PHOTO X Y
"""

import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image

from listright import allowed_values, ebay
from listright.cutout import cut_out_options
from listright.describe import caption, item_words
from listright.photo_checks import Problem, check_photo
from listright.pick_details import MAX_VALUES, Pick, image_vector, pick_aspect, pick_category
from listright.retrieve import Match, load_catalog, similar
from listright.write_listing import Draft, write

ASPECTS = ["Type", "Color", "Material", "Style"]  # offered to the seller when the category has a value list
# Predicted from the photo. Style and Material are left to the seller: on labelled catalog products
# zero-shot Style was right 16% of the time and Material 51.5% when it answered (5-17% for lamps and
# tables), far below the 90% bar Color and Category meet (docs/results.md, 24 Dec).
PREDICTED = ["Type", "Color"]
# Below this, even the closest of the 6,363 catalog products is far away: the item is not one of the
# 10 home categories the trained picker knows, so its answer isn't put first (scripts/scope_eval.py).
MIN_CATALOG_SIMILARITY = 0.65


@dataclass
class Listing:
    problems: list[Problem]
    cutout: np.ndarray
    category: Pick
    details: dict[str, Pick]
    matches: list[Match]
    draft: Draft | None
    values_source: str
    caption: str = ""                                       # what Florence-2 saw in the whole photo
    suggestions: list[dict] = field(default_factory=list)   # up to 3 eBay leaf categories, best first
    vector: list[float] = field(default_factory=list)       # the cut-out's SigLIP vector, for /details
    outline: int = 0                                         # which of SAM's options was cut out
    outlines: list = field(default_factory=list)             # (index, small BGR preview) the seller can switch to


def values_file() -> str:
    """Real eBay values when fetched, else the labelled draft."""
    return "ebay_us" if (allowed_values.FOLDER / "ebay_us.json").exists() else "ebay_us_draft"


# eBay's Brand list (4,563 names) includes plain words like "Durable" and "Tilt"; MPN/Model are free text.
# Copied brands come from the catalog examples, and catalog brands are still in the vocabulary.
NOT_FACT_LISTS = ebay.NOT_FACT_LISTS


def fact_vocabulary(aspects: dict, rows: list[dict] | None = None) -> set[str]:
    """Every word or phrase that states a fact about this item: the category's eBay values
    (except brand lists), plus every brand, color, material and style in the 6,363-product
    catalog. The writer may only use one of these if the seller confirmed it.

    Only this category's values: "Design" is a wall-art Subject, not a fact about a chair.
    Values under 3 letters are skipped ("A" is an Energy Star class).
    """
    vocab = {v for name, a in aspects.items() if name not in NOT_FACT_LISTS for v in a["values"]}
    for r in rows if rows is not None else load_catalog()[0]:
        for f in ("brand", "color", "material", "style"):
            v = r[f].strip()
            if v and len(v.split()) <= 3 and v.lower() not in ("unknown", "brand 3"):
                vocab.add(v)
        # "Pinzon by Amazon", "Amazon Brand - Solimo" -> also "Pinzon", "Solimo"
        vocab |= {part.strip() for sep in (" by ", " - ") if sep in r["brand"]
                  for part in r["brand"].split(sep) if part.strip()}
    vocab |= proper_names(rows if rows is not None else load_catalog()[0])
    return {v for v in vocab if len(v.strip()) >= 3}


_names: dict[tuple, set[str]] = {}


def proper_names(rows: list[dict]) -> set[str]:
    """Words the catalog only ever writes capitalized, never lowercase: product-line and model
    names like "Essentials", "Decatur", "Goodwin" (the writer copied them into titles, 25 Dec).
    A plain word ("modern", "office") shows up lowercase somewhere in 6,363 names and bullets.
    """
    key = (len(rows), rows[0].get("item_id", "") if rows else "")
    if key not in _names:
        upper, lower = Counter(), set()
        for r in rows:
            for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", f"{r.get('item_name', '')} {r.get('bullets', '')}"):
                (lower.add(w.lower()) if w[0].islower() else upper.update([w.lower()]))
        _names[key] = {w for w, n in upper.items() if n >= 2 and w not in lower}
    return _names[key]


@contextmanager
def timed(timings: dict, step: str):
    """Adds the step's wall time in ms to timings (logged per request: where the seconds go)."""
    t0 = time.perf_counter()
    yield
    timings[step] = round(1000 * (time.perf_counter() - t0))


def run(image: np.ndarray, x: int, y: int, search=similar, write_draft: bool = True,
        timings: dict | None = None, choice: int | None = None, more: tuple = ()) -> Listing:
    """search(vec, k, category) -> list[Match]: in-memory NumPy by default; the API passes pgvector.

    write_draft=False: the web page writes the title later, after the seller confirms the details.
    timings: filled with ms per step (cutout, checks, embed, pick_category, pick_details, search, write).
    """
    t = {} if timings is None else timings
    with timed(t, "cutout"):
        white, mask, outlines, outline = cut_out_options(image, x, y, choice, more)
    with timed(t, "checks"):
        problems = check_photo(image, mask)
    cut_pil = Image.fromarray(cv2.cvtColor(white, cv2.COLOR_BGR2RGB))
    with timed(t, "embed"):
        vec = image_vector(cut_pil)
    with timed(t, "caption"):  # the whole photo was right more often (15 vs 12 of 28); both together 17
        seen = caption(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        seen_cut = caption(cut_pil)

    market = values_file()
    table = allowed_values.load(market)
    with timed(t, "scope"):
        closest = search(vec, k=1, category=None)
    closeness = closest[0].similarity if closest else 0.0
    with timed(t, "pick_category"):
        category = pick_category(vec)
    if closeness < MIN_CATALOG_SIMILARITY:  # far from every home item: the 10-category picker doesn't apply
        category = Pick(None, category.score, category.margin, category.runner_up)
    with timed(t, "suggest"):
        found = ([ebay.categories()[ebay_id(category.value)]] if category.value else []) \
            + list(ebay.suggest(item_words(seen))) + list(ebay.suggest(item_words(seen_cut)))
    seen_info = {"caption": seen, "suggestions": list({c["id"]: c for c in found}.values())[:3],
                 "vector": [round(float(v), 5) for v in vec], "outline": outline, "outlines": outlines}
    if category.value is None:  # not one of our 10 for sure: similar items from any category
        with timed(t, "search"):
            matches = search(vec, k=5, category=None)
        return Listing(problems, white, category, {}, matches, None, table["_source"], **seen_info)

    with timed(t, "pick_details"):
        details = {a: pick_aspect(vec, category.value, a, allowed_values.values(category.value, a, market))
                   for a in PREDICTED if allowed_values.values(category.value, a, market)}
    with timed(t, "search"):
        matches = search(vec, k=5, category=category.value)
    # Command line: confident picks count as confirmed. The web page asks the seller first.
    with timed(t, "write"):
        draft = (write_title(category.value, {a: p.value for a, p in details.items() if p.value}, matches)
                 if write_draft else None)
    return Listing(problems, white, category, details, matches, draft, table["_source"], **seen_info)


def ebay_id(category: str) -> str:
    """Our category (LAMP) -> its eBay leaf category id."""
    return next(i for i, ours in ebay.ours().items() if ours == category)


def choices(market: str | None = None) -> dict[str, dict[str, list[str]]]:
    """category -> aspect -> eBay's values, for the aspects ListRight fills in."""
    market = market or values_file()
    table = allowed_values.load(market)
    return {cat: {a: vals for a in ASPECTS if (vals := allowed_values.values(cat, a, market))}
            for cat in table if not cat.startswith("_")}


def write_title(category: str, details: dict[str, str], matches: list[Match],
                rows: list[dict] | None = None) -> Draft:
    """Title + description from the details the seller confirmed.

    Raises ValueError for anything not on eBay's list: the page only offers list values,
    but the server checks again so nothing else can get in.
    rows: catalog rows for the fact vocabulary (the API passes Postgres rows); default: catalog.csv.
    """
    market = values_file()
    allowed = choices(market).get(category)
    if allowed is None:
        raise ValueError(f"unknown category {category!r}")
    for aspect, value in details.items():
        if value not in allowed.get(aspect, []):
            raise ValueError(f"{value!r} is not one of eBay's {aspect} values for {category}")
    confirmed = {"Category": category.replace("_", " ").title()} | details
    return write(confirmed, matches, fact_vocabulary(allowed_values.load(market)[category]["aspects"], rows))


def write_for(category_id: str, details: dict[str, str], matches: list[Match],
              rows: list[dict] | None = None, item: str = "") -> Draft:
    """write_title for any eBay leaf category. Every detail must be one eBay accepts for the category,
    and a value from eBay's list where it has one (Brand, MPN and Model are typed).
    Catalog examples only for our 10 categories: a furniture title is no wording example for sneakers.
    item: the seller's words for what it is ("x-wing lamp"). Outside our 10 categories they replace the
    category name as the fact for what the item is: "Desk & Shelf Models" made the writer call an X-wing
    model "furniture" (28 Dec). Our 10 keep the measured formula title.
    Raises ValueError (bad input) or ebay.Unavailable (eBay can't be asked for the category's details).
    """
    leaf = ebay.categories().get(category_id)
    if leaf is None:
        raise ValueError(f"{category_id!r} is not an eBay leaf category")
    aspects = ebay.aspects(category_id)
    for aspect, value in details.items():
        if aspect not in aspects:
            raise ValueError(f"{aspect!r} is not one of eBay's details for {leaf['name']}")
        values = aspects[aspect]["values"]
        if aspect not in NOT_FACT_LISTS and values and value not in values:
            raise ValueError(f"{value!r} is not one of eBay's {aspect} values for {leaf['name']}")
    ours = ebay.ours().get(category_id)
    if ours or not item.strip():
        confirmed = {"Category": ours.replace("_", " ").title() if ours else leaf["name"]} | details
    else:
        confirmed = {"Item": title_words(item)} | details
    examples = [m for m in matches if m.product_type == ours] if ours else []
    return write(confirmed, examples, fact_vocabulary(aspects, rows))


def title_words(text: str) -> str:
    """ "x-wing lamp" -> "X-Wing Lamp"; small words stay lower case ("Model of a Fighter Jet"), "LED" stays."""
    small = {"a", "an", "and", "the", "of", "for", "with", "in", "on", "or", "to"}
    words = " ".join(text.split()).strip(" .").split(" ")
    return " ".join(w.lower() if i and w.lower() in small else w if w.isupper() else w.title()
                    for i, w in enumerate(words))


SHOWN = ["Type", "Color", "Material", "Style"]  # shown for every category that has them, after the required ones


def details_for(category_id: str, vec: np.ndarray) -> dict:
    """What the page asks about for one eBay category: eBay's required details, then Type, Color,
    Material and Style. Each row has eBay's values (empty = typed, like Brand) and, where ListRight
    looked, its pick. "Sure" only where it was measured: our 10 categories. Elsewhere Color and Type
    are at most "likely" (a Check stamp); other required details get a short list, no pre-filled answer.
    Raises ebay.Unavailable when the category's details can't be fetched.
    """
    aspects = ebay.aspects(category_id)
    ours = ebay.ours().get(category_id)
    names = list(dict.fromkeys([a for a, v in aspects.items() if v["required"]] + [a for a in SHOWN if a in aspects]))
    rows = []
    for name in names:
        values = [] if name in NOT_FACT_LISTS else aspects[name]["values"]
        pick = None
        if values and len(values) <= MAX_VALUES and (name in PREDICTED or aspects[name]["required"]):
            pick = pick_aspect(vec, ours or "item", name, values)
            if name not in PREDICTED:  # zero-shot Style was right 16% of the time: offer, don't pre-fill
                pick = replace(pick, value=None, likely=None)
            elif not ours and pick.value:  # Color and Type were calibrated on our 10 home categories only
                pick = replace(pick, value=None, likely=pick.value)
        rows.append({"name": name, "required": aspects[name]["required"], "values": values, "pick": pick})
    return {"category": ebay.categories()[category_id], "rows": rows, "more": [a for a in aspects if a not in names]}


def main() -> None:
    path, x, y = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    r = run(cv2.imread(path), x, y)
    print("values:", r.values_source)
    print("photo problems:", [p.message for p in r.problems] or "none")
    print("ListRight saw:", r.caption)
    print("eBay categories:", [c["path"] for c in r.suggestions])
    c = r.category
    print(f"category: {c.value or 'NOT SURE'} (margin {c.margin:.3f}, runner-up {c.runner_up})")
    for a, p in r.details.items():
        print(f"  {a}: {p.value or 'NOT SURE'} (margin {p.margin:.3f}, runner-up {p.runner_up})")
    for m in r.matches:
        print(f"  similar {m.similarity:.2f}  {m.item_name[:70]}")
    if r.draft:
        d = r.draft
        print(f"title: {d.title}\ndescription: {d.description}")
        print("rejected invented terms:", [p.term for p in d.rejected] or "none",
              "| fallback used" if d.used_fallback else "")
        for s in d.suggestions:
            print(f"  suggestion: {s.aspect} = {s.value}  (from {s.source_item}: {s.source_name[:50]})")


if __name__ == "__main__":
    main()
