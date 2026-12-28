"""Allowed listing values per marketplace: the only values pick_details may output.

One JSON file per marketplace in allowed_values/ (ebay_us.json from
scripts/fetch_ebay_aspects.py). Adding a marketplace means adding a file, not code.
"""

import json
from functools import cache
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "allowed_values"


@cache
def load(marketplace: str = "ebay_us", folder: Path = FOLDER) -> dict:
    return json.loads((folder / f"{marketplace}.json").read_text(encoding="utf-8"))


def values(category: str, aspect: str, marketplace: str = "ebay_us", folder: Path = FOLDER) -> list[str]:
    """Allowed values for one aspect of one of our categories ([] if free text or unknown)."""
    aspects = load(marketplace, folder).get(category, {}).get("aspects", {})
    return aspects.get(aspect, {}).get("values", [])
