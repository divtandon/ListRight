"""eBay's whole US category tree, flattened to its leaf categories (the ones a listing goes in).

Saves allowed_values/ebay_us_categories.json: [{"id", "name", "path"}], path = "Home & Garden > Lamps…".
Uses the same free application token as fetch_ebay_aspects.py (no user login).

Usage: python scripts/fetch_ebay_categories.py
"""

import json
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright.ebay import API, MARKETPLACE, app_token  # noqa: E402
from listright.ebay import get as _get  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "allowed_values" / "ebay_us_categories.json"


def leaves(node: dict, path: tuple[str, ...] = ()) -> list[dict]:
    """Walk the tree; a node without children is a leaf. The root ("Root") is left out of paths."""
    cat = node["category"]
    here = path if cat["categoryName"] == "Root" else (*path, cat["categoryName"])
    kids = node.get("childCategoryTreeNodes", [])
    if not kids:
        return [{"id": cat["categoryId"], "name": cat["categoryName"], "path": " > ".join(here)}]
    return [leaf for k in kids for leaf in leaves(k, here)]


def main() -> None:
    load_dotenv()
    cid, secret = os.getenv("EBAY_CLIENT_ID"), os.getenv("EBAY_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("EBAY_CLIENT_ID / EBAY_CLIENT_SECRET missing from .env")
    token = app_token(cid, secret)
    tree = _get(f"{API}/commerce/taxonomy/v1/get_default_category_tree_id?marketplace_id={MARKETPLACE}",
                token)["categoryTreeId"]
    root = _get(f"{API}/commerce/taxonomy/v1/category_tree/{tree}", token)["rootCategoryNode"]
    cats = leaves(root)
    OUT.write_text(json.dumps({"_source": f"eBay Taxonomy API, {MARKETPLACE}, tree {tree}, fetched {date.today()}",
                               "categories": cats}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cats)} leaf categories -> {OUT.name}")


if __name__ == "__main__":
    main()
