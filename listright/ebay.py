"""eBay's Taxonomy API with the free application token (client-credentials grant, no user login).

- suggest(text): eBay's own category suggestions for a few words ("x-wing lamp" -> Lamps).
- aspects(category_id): the details eBay accepts for that category, with their standard values.

Keys: EBAY_CLIENT_ID / EBAY_CLIENT_SECRET in the environment, never printed. Without them (tests,
CI, a Space without the secrets) suggest() searches the saved category names instead, and aspects()
only knows our 10 categories from allowed_values/ebay_us.json.
"""

import base64
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from functools import cache, lru_cache

from listright import allowed_values

API = "https://api.ebay.com"
SCOPE = "https://api.ebay.com/oauth/api_scope"
MARKETPLACE = "EBAY_US"
TREE = "0"  # EBAY_US default category tree
NOT_FACT_LISTS = {"Brand", "MPN", "Model"}  # long or free-text lists: typed, not picked


class Unavailable(Exception):
    """eBay can't be asked (no keys, or eBay is down)."""


def get(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def app_token(client_id: str, secret: str) -> str:
    """Client-credentials grant -> 2-hour application token. Never printed."""
    creds = base64.b64encode(f"{client_id}:{secret}".encode()).decode()
    body = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": SCOPE}).encode()
    req = urllib.request.Request(f"{API}/identity/v1/oauth2/token", data=body, headers={
        "Content-Type": "application/x-www-form-urlencoded", "Authorization": f"Basic {creds}"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)["access_token"]


def simplify(aspects: list[dict]) -> dict:
    """Keep what the page needs: required?, selection-only?, allowed values."""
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


_token: tuple[str, float] | None = None
_lock = threading.Lock()
# eBay allows the Taxonomy API 5,000 calls a day. Counted per process: the API and the worker together
# stay under it. Past this, work offline until tomorrow.
DAILY_BUDGET = 2000
_spent: list = [time.strftime("%Y-%m-%d"), 0]


def spend() -> None:
    """Count one eBay call against today's budget. shortcut: per server process, resets on restart."""
    with _lock:
        today = time.strftime("%Y-%m-%d")
        if _spent[0] != today:
            _spent[:] = [today, 0]
        if _spent[1] >= DAILY_BUDGET:
            raise Unavailable("today's eBay budget is used up")
        _spent[1] += 1


def token() -> str:
    global _token
    cid, secret = os.getenv("EBAY_CLIENT_ID"), os.getenv("EBAY_CLIENT_SECRET")
    if not cid or not secret:
        raise Unavailable("no eBay keys on this server")
    with _lock:
        if _token is None or _token[1] < time.time():
            _token = (app_token(cid, secret), time.time() + 3600)  # eBay's lasts 2 h; renew after 1
        return _token[0]


@cache
def categories() -> dict[str, dict]:
    """id -> {"id", "name", "path"} for eBay's 15,111 US leaf categories (scripts/fetch_ebay_categories.py)."""
    data = json.loads((allowed_values.FOLDER / "ebay_us_categories.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["categories"]}


@cache
def ours() -> dict[str, str]:
    """eBay category id -> our category (LAMP...) for the 10 with trained pickers and catalog examples."""
    table = allowed_values.load()
    return {v["ebay_category_id"]: k for k, v in table.items() if not k.startswith("_")}


# Caption filler ("a pair of white shoes sitting on top of a box") and colors: never what the item is.
FILLER = {"the", "and", "with", "pair", "top", "sitting", "standing", "front", "next", "side", "close", "view",
          "photo", "picture", "image", "background", "surface", "white", "black", "gray", "grey", "red", "blue",
          "green", "brown", "silver", "gold", "dark", "light", "small", "large", "big", "inside"}


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2} - FILLER


@cache
def _rarity() -> dict[str, float]:
    """A word in few category names says more ("microwave") than one in many ("other")."""
    from math import log
    counts: dict[str, int] = {}
    for c in categories().values():
        for w in _words(c["name"]):
            counts[w] = counts.get(w, 0) + 1
    return {w: log(len(categories()) / n) for w, n in counts.items()}


def search_names(text: str, k: int = 3) -> list[dict]:
    """Offline stand-in for eBay's suggestions: names sharing the rarest words with the text, shorter paths first."""
    # shortcut: word overlap misses synonyms ("couch" vs "Sofas") and the main noun; only for when eBay is unreachable
    want, rarity = _words(text), _rarity()
    scored = [(sum(rarity[w] for w in want & _words(c["name"])), -len(c["path"]), c) for c in categories().values()]
    return [c for score, _, c in sorted(scored, key=lambda s: s[:2], reverse=True)[:k] if score]


def suggest(text: str, k: int = 3) -> tuple[dict, ...]:
    """eBay's best leaf categories for a few words, best first. Offline word search if eBay can't be asked."""
    text = " ".join(text.lower().split())[:100]  # "X-wing  Lamp" and "x-wing lamp" share one cache entry
    if not text:
        return ()
    try:
        return _ask(text)[:k]
    except (Unavailable, OSError, ValueError):
        return tuple(search_names(text, k))  # not cached: eBay is asked again next time


@lru_cache(maxsize=4096)
def _ask(text: str) -> tuple[dict, ...]:
    tok = token()
    spend()
    found = get(f"{API}/commerce/taxonomy/v1/category_tree/{TREE}/get_category_suggestions?"
                f"q={urllib.parse.quote(text)}", tok).get("categorySuggestions", [])
    leaves = categories()
    return tuple(leaves[s["category"]["categoryId"]] for s in found if s["category"]["categoryId"] in leaves)


@lru_cache(maxsize=512)
def aspects(category_id: str) -> dict:
    """The details eBay accepts for a leaf category: name -> {required, mode, multi, values}."""
    if category_id in ours():
        return allowed_values.load()[ours()[category_id]]["aspects"]
    tok = token()
    spend()
    try:
        data = get(f"{API}/commerce/taxonomy/v1/category_tree/{TREE}/get_item_aspects_for_category?"
                   f"category_id={urllib.parse.quote(category_id)}", tok)
    except (OSError, ValueError) as e:
        raise Unavailable("eBay didn't answer") from e
    return simplify(data.get("aspects", []))
