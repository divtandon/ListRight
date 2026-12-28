"""Fetch eBay's allowed listing values for our 10 categories (Taxonomy API).

Writes allowed_values/ebay_us.json: for each of our categories, the eBay leaf
category it maps to and every aspect (Color, Material, Type...) with its
allowed values. pick_details.py only ever chooses from this file.

Needs EBAY_CLIENT_ID and EBAY_CLIENT_SECRET in .env (production keyset).
Uses an app token only (client-credentials grant): no eBay user login.

Usage:  python scripts/fetch_ebay_aspects.py            # suggest + fetch
        python scripts/fetch_ebay_aspects.py --dry-run  # only show category matches
"""

import argparse
import base64
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

API = "https://api.ebay.com"
SCOPE = "https://api.ebay.com/oauth/api_scope"
MARKETPLACE = "EBAY_US"
OUT = Path(__file__).resolve().parents[1] / "allowed_values" / "ebay_us.json"

# Our ABO category -> search words for getCategorySuggestions.
SEARCH = {
    "CHAIR": "accent chair", "SOFA": "sofa", "RUG": "area rug", "TABLE": "coffee table",
    "WALL_ART": "wall art print", "LAMP": "table lamp", "PLANTER": "plant pot planter",
    "JAR": "decorative jar", "STOOL_SEATING": "bar stool", "PILLOW": "decorative throw pillow",
}
# After checking --dry-run output by eye, pin a leaf category id here to override the top suggestion.
PINNED: dict[str, str] = {
    "PLANTER": "260926",  # Planters & Vases (decor) over the top suggestion, garden "Baskets, Pots, Window Boxes"
}


def _get(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def app_token(client_id: str, secret: str) -> str:
    """Client-credentials grant -> 2-hour application token. Never printed."""
    creds = base64.b64encode(f"{client_id}:{secret}".encode()).decode()
    body = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": SCOPE}).encode()
    req = urllib.request.Request(f"{API}/identity/v1/oauth2/token", data=body, headers={
        "Content-Type": "application/x-www-form-urlencoded", "Authorization": f"Basic {creds}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["access_token"]


def simplify(aspects: list[dict]) -> dict:
    """Keep what pick_details needs: required?, selection-only?, allowed values."""
    out = {}
    for a in aspects:
        c = a.get("aspectConstraint", {})
        out[a["localizedAspectName"]] = {
            "required": c.get("aspectRequired", False),
            "mode": c.get("aspectMode"),  # SELECTION_ONLY or FREE_TEXT
            "multi": c.get("itemToAspectCardinality") == "MULTI",
            "values": [v["localizedValue"] for v in a.get("aspectValues", [])],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only print category matches")
    args = ap.parse_args()

    load_dotenv()
    cid, secret = os.getenv("EBAY_CLIENT_ID"), os.getenv("EBAY_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("EBAY_CLIENT_ID / EBAY_CLIENT_SECRET missing from .env")
    token = app_token(cid, secret)

    tree = _get(f"{API}/commerce/taxonomy/v1/get_default_category_tree_id?marketplace_id={MARKETPLACE}",
                token)["categoryTreeId"]
    base = f"{API}/commerce/taxonomy/v1/category_tree/{tree}"

    result = {"_source": f"eBay Taxonomy API, {MARKETPLACE}, tree {tree}, fetched {date.today()}"}
    for ours, words in SEARCH.items():
        sugg = _get(f"{base}/get_category_suggestions?q={urllib.parse.quote(words)}", token)
        options = [(s["category"]["categoryId"], s["category"]["categoryName"],
                    " > ".join(a["categoryName"] for a in reversed(s.get("categoryTreeNodeAncestors", []))))
                   for s in sugg.get("categorySuggestions", [])]
        cat_id = PINNED.get(ours) or options[0][0]
        name = next((n for i, n, _ in options if i == cat_id), "(pinned)")
        print(f"{ours:14} -> {cat_id} {name}")
        if args.dry_run:
            for i, n, path in options[:5]:
                print(f"{'':17}{i:>8}  {path} > {n}")
            continue
        aspects = _get(f"{base}/get_item_aspects_for_category?category_id={cat_id}", token)
        result[ours] = {"ebay_category_id": cat_id, "ebay_category_name": name,
                        "aspects": simplify(aspects.get("aspects", []))}

    if not args.dry_run:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
