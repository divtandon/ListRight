import asyncio
import io
import json
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from listright import api
from listright.api import decode, plain
from listright.pick_details import Pick
from listright.pipeline import Listing
from listright.write_listing import Draft


def jpeg(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "red").save(buf, "JPEG")
    return buf.getvalue()


def test_plain_makes_valid_json():
    @dataclass
    class Pick:
        value: str | None
        margin: float

    out = plain({"category": Pick("CHAIR", float("inf")), "scores": [np.float32(0.5)]})
    assert out == {"category": {"value": "CHAIR", "margin": None}, "scores": [0.5]}
    json.dumps(out, allow_nan=False)  # raises if any inf/nan or NumPy type is left


def test_decode_photo():
    assert decode(jpeg(40, 30)).shape == (30, 40, 3)


def test_decode_rejects_non_image():
    with pytest.raises(HTTPException) as e:
        decode(b"hello")
    assert e.value.status_code == 415


def test_decode_turns_phone_photo_upright():
    buf, exif = io.BytesIO(), Image.Exif()
    exif[274] = 6  # EXIF orientation "rotate 90": how phones store upright portrait photos
    Image.new("RGB", (40, 30), "red").save(buf, "JPEG", exif=exif.tobytes())
    assert decode(buf.getvalue()).shape == (40, 30, 3)


def test_decode_rejects_other_formats():
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(buf, "GIF")
    with pytest.raises(HTTPException) as e:
        decode(buf.getvalue())
    assert e.value.status_code == 415


def test_decode_rejects_huge_image_before_decoding(monkeypatch):
    monkeypatch.setattr("listright.api.MAX_PIXELS", 40 * 30 - 1)
    with pytest.raises(HTTPException) as e:
        decode(jpeg(40, 30))
    assert e.value.status_code == 413


# --- endpoints, with the models and database replaced by fakes ---

client = TestClient(api.app)


class FakeDB:
    def __init__(self, up=True):
        self.up = up

    @contextmanager
    def connect(self):
        if not self.up:
            raise OSError("connection refused")
        yield type("Conn", (), {"execute": lambda self, q: None})()


def fake_run(image, x, y, search, write_draft=True, timings=None, choice=None, more=()):
    white = np.full((20, 20, 3), 255, np.uint8)
    return Listing(problems=[], cutout=white,
                   category=Pick("CHAIR", 0.1, float("inf"), None), details={}, matches=[],
                   draft=Draft("Black Chair", "A black chair.", False), values_source="test",
                   outline=choice or 0, outlines=[(0, white), (2, white)])


@pytest.mark.parametrize("up, status", [(True, 200), (False, 503)])
def test_health(monkeypatch, up, status):
    monkeypatch.setattr(api, "db", FakeDB(up))
    r = client.get("/health")
    assert r.status_code == status
    assert r.headers["X-Request-ID"]


def test_analyze_returns_listing(monkeypatch):
    monkeypatch.setattr(api.pipeline, "run", fake_run)
    r = client.post("/analyze?x=5&y=5", content=jpeg(40, 30))
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == {"value": "CHAIR", "score": 0.1, "margin": None, "runner_up": None, "guess": None,
                                "options": [], "likely": None}
    assert body["draft"]["title"] == "Black Chair"
    assert body["cutout_jpeg"]
    assert [o["index"] for o in body["outlines"]] == [0, 2] and all(o["jpeg"] for o in body["outlines"])


def test_analyze_takes_the_sellers_extra_taps(monkeypatch):
    seen = {}
    monkeypatch.setattr(api.pipeline, "run", lambda *a, more=(), **k: seen.update(more=more) or fake_run(*a, **k))
    assert client.post("/analyze?x=5&y=5&more=1,2,1;30,20,0", content=jpeg(40, 30)).status_code == 200
    assert seen["more"] == ((1, 2, 1), (30, 20, 0))
    assert client.post("/analyze?x=5&y=5&more=1,2,7", content=jpeg(40, 30)).status_code == 422     # label is 0 or 1
    assert client.post("/analyze?x=5&y=5&more=" + ";".join(["1,1,1"] * 9), content=jpeg(40, 30)).status_code == 422
    assert client.post("/analyze?x=5&y=5&more=99,2,1", content=jpeg(40, 30)).status_code == 422   # off the photo


def test_analyze_cuts_out_the_outline_the_seller_picked(monkeypatch):
    monkeypatch.setattr(api.pipeline, "run", fake_run)
    assert client.post("/analyze?x=5&y=5&choice=2", content=jpeg(40, 30)).json()["outline"] == 2
    assert client.post("/analyze?x=5&y=5&choice=3", content=jpeg(40, 30)).status_code == 422  # SAM gives 3


@pytest.mark.parametrize("query, content, status", [
    ("x=5&y=5", b"hello", 415),            # not a photo
    ("x=40&y=5", None, 422),               # tap just outside a 40-wide photo
    ("x=-1&y=5", None, 422),               # negative tap
    ("y=5", None, 422),                    # missing x
])
def test_analyze_rejects_bad_requests(monkeypatch, query, content, status):
    monkeypatch.setattr(api.pipeline, "run", fake_run)
    r = client.post(f"/analyze?{query}", content=content if content is not None else jpeg(40, 30))
    assert r.status_code == status


def test_analyze_rejects_oversized_body(monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 100)
    assert client.post("/analyze?x=1&y=1", content=jpeg(40, 30)).status_code == 413


def test_analyze_busy_returns_503(monkeypatch):
    monkeypatch.setattr(api, "busy", asyncio.Semaphore(0))  # as if another photo is being analyzed
    assert client.post("/analyze?x=1&y=1", content=jpeg(40, 30)).status_code == 503


def test_cors_allows_only_the_web_page():
    ok = client.options("/analyze", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/analyze", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_choices(monkeypatch):
    monkeypatch.setattr(api.pipeline, "choices", lambda: {"CHAIR": {"Color": ["Black", "White"]}})
    assert client.get("/choices").json() == {"CHAIR": {"Color": ["Black", "White"]}}


@pytest.fixture(autouse=True)
def logged_in(monkeypatch):
    """Every request acts as user 1, except where a test removes this; models run inline (no Redis)."""
    monkeypatch.setattr(api, "QUEUED", False)
    client.app.dependency_overrides[api.auth.current_user] = lambda: 1
    client.app.dependency_overrides[api.auth.user_or_guest] = lambda: 1
    yield
    client.app.dependency_overrides.clear()


def test_a_guest_can_only_use_the_sample_photo(monkeypatch):
    client.app.dependency_overrides.clear()
    seen = []
    monkeypatch.setattr(api.pipeline, "run", lambda image, *a, **k: seen.append(image.shape) or fake_run(image, *a, **k))
    assert client.post("/analyze?x=1&y=1", content=jpeg(40, 30)).status_code == 401  # own photo: log in
    r = client.post("/analyze?x=339&y=274&sample=true", content=jpeg(40, 30))  # a body is ignored
    assert r.status_code == 200 and seen == [(768, 768, 3)]
    monkeypatch.setattr(api, "write_listing", lambda req: {"title": "t"})
    assert client.post("/write", json={"category_id": "54235"}).status_code == 200
    assert client.post("/uploads?content_type=image/jpeg&size=10").status_code == 401
    assert client.get("/listings").status_code == 401
    assert client.post("/listings", json={}).status_code in (401, 422)


def test_a_logged_in_user_can_run_the_sample_too(monkeypatch):
    monkeypatch.setattr(api.pipeline, "run", fake_run)
    assert client.post("/analyze?x=339&y=274&sample=true").status_code == 200


def test_the_sample_photo_is_served():
    r = client.get("/sample.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"


def test_saved_listings_are_private(eng, monkeypatch):
    from listright.auth import create_user
    with eng.begin() as conn:
        me, other = create_user(conn, "me@example.com", "password1"), create_user(conn, "o@example.com", "password1")
    monkeypatch.setattr(api, "db", eng)
    body = {"category": "CHAIR", "title": "Black Office Chair", "description": "A black office chair.",
            "predicted": {"Type": "Office Chair", "Color": None}, "final": {"Type": "Office Chair", "Color": "Black"}}
    client.app.dependency_overrides[api.auth.current_user] = lambda: me
    assert client.post("/listings", json=body).status_code == 200
    mine = client.get("/listings").json()
    assert [m["title"] for m in mine] == ["Black Office Chair"] and mine[0]["final"]["Color"] == "Black"
    assert mine[0]["photo"] is None
    client.app.dependency_overrides[api.auth.current_user] = lambda: other
    assert client.get("/listings").json() == []


@pytest.fixture(autouse=True)
def no_catalog_db(monkeypatch):
    monkeypatch.setattr(api, "catalog_rows", lambda: [])  # /write reads catalog rows from Postgres


def test_saved_listing_keeps_a_small_photo(eng, monkeypatch):
    import base64
    import cv2
    import numpy as np
    from listright.auth import create_user
    with eng.begin() as conn:
        me = create_user(conn, "p@example.com", "password1")
    monkeypatch.setattr(api, "db", eng)
    client.app.dependency_overrides[api.auth.current_user] = lambda: me
    big = cv2.imencode(".jpg", np.full((1200, 900, 3), 200, np.uint8))[1].tobytes()
    body = {"category": "CHAIR", "title": "T", "description": "D", "photo_jpeg": base64.b64encode(big).decode()}
    assert client.post("/listings", json=body).status_code == 200
    thumb = base64.b64decode(client.get("/listings").json()[0]["photo"])
    assert cv2.imdecode(np.frombuffer(thumb, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (480, 360)
    bad = client.post("/listings", json={**body, "photo_jpeg": base64.b64encode(b"not a photo").decode()})
    assert bad.status_code == 415
    assert api.thumbs.acquire() and api.thumbs.acquire()  # two saves already shrinking photos
    try:
        assert client.post("/listings", json=body).status_code == 503
    finally:
        api.thumbs.release(); api.thumbs.release()


def test_write_returns_draft(monkeypatch):
    seen = {}

    def fake_write_for(category_id, details, matches, rows=None, item=""):
        seen.update(category_id=category_id, details=details, item=item)
        return Draft("Black Chair", "A black chair.", False)

    monkeypatch.setattr(api.pipeline, "write_for", fake_write_for)
    r = client.post("/write", json={"category_id": "54235", "details": {"Color": "Black"}, "match_ids": [],
                                    "item": "black desk chair"})
    assert r.status_code == 200 and r.json()["title"] == "Black Chair"
    assert seen == {"category_id": "54235", "details": {"Color": "Black"}, "item": "black desk chair"}


def test_write_rejects_values_not_on_ebays_list(monkeypatch):
    def refuse(category_id, details, matches, rows=None, item=""):
        raise ValueError("'Charcoal' is not one of eBay's Color values for Chairs")

    monkeypatch.setattr(api.pipeline, "write_for", refuse)
    r = client.post("/write", json={"category_id": "54235", "details": {"Color": "Charcoal"}})
    assert r.status_code == 422 and "Charcoal" in r.json()["detail"]


def test_write_limits_similar_products_and_needs_a_category_id():
    r = client.post("/write", json={"category_id": "54235", "match_ids": [str(i) for i in range(6)]})
    assert r.status_code == 422
    assert client.post("/write", json={"category_id": "CHAIR"}).status_code == 422  # ids are digits


def test_write_needs_a_leaf_and_is_capped_per_visitor(monkeypatch):
    assert client.post("/write", json={"category_id": "1"}).status_code == 422  # not an eBay leaf
    monkeypatch.setattr(api, "lookup_allowed", lambda ip, now=None: False)
    assert client.post("/write", json={"category_id": "54235"}).status_code == 429


def test_categories_come_from_ebay_for_anyone(monkeypatch):
    client.app.dependency_overrides.clear()
    monkeypatch.setattr(api.ebay, "suggest", lambda q: ({"id": "112581", "name": "Lamps", "path": "Home > Lamps"},))
    r = client.get("/categories?q=x-wing lamp")
    assert r.status_code == 200 and r.json()[0]["name"] == "Lamps"
    assert client.get("/categories?q=" + "a" * 101).status_code == 422


def test_category_lookups_are_capped_per_visitor(monkeypatch):
    monkeypatch.setattr(api, "_lookups", api.defaultdict(api.deque))
    assert all(api.lookup_allowed("1.2.3.4", now=100.0) for _ in range(api.LOOKUPS_PER_WINDOW))
    assert not api.lookup_allowed("1.2.3.4", now=100.0)
    assert api.lookup_allowed("5.6.7.8", now=100.0)                               # someone else
    assert api.lookup_allowed("1.2.3.4", now=100.0 + api.LOOKUP_WINDOW_S + 1)     # later


def test_details_check_the_category_and_the_vector(monkeypatch):
    seen = {}

    def fake_details(category_id, vec):
        seen["norm"] = float((vec ** 2).sum()) ** 0.5
        return {"category": {"id": category_id}, "rows": [], "more": []}

    monkeypatch.setattr(api.pipeline, "details_for", fake_details)
    r = client.post("/details", json={"category_id": "112581", "vector": [2.0] * 768})
    assert r.status_code == 200 and abs(seen["norm"] - 1) < 1e-5  # unit length again, whatever the page sent
    assert client.post("/details", json={"category_id": "1", "vector": [1.0] * 768}).status_code == 422  # not a leaf
    assert client.post("/details", json={"category_id": "112581", "vector": [0.0] * 768}).status_code == 422
    assert client.post("/details", json={"category_id": "112581", "vector": [1.0] * 10}).status_code == 422


def test_details_say_when_ebay_cant_be_asked(monkeypatch):
    def down(category_id, vec):
        raise api.ebay.Unavailable("no keys")

    monkeypatch.setattr(api.pipeline, "details_for", down)
    r = client.post("/details", json={"category_id": "112581", "vector": [1.0] * 768})
    assert r.status_code == 503 and "eBay" in r.json()["detail"]


def test_serves_web_page_and_keeps_api_routes(tmp_path, monkeypatch):
    import importlib
    (tmp_path / "index.html").write_text("<h1>ListRight page</h1>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("1")
    monkeypatch.setenv("LISTRIGHT_WEB", str(tmp_path))
    web_api = importlib.reload(api)
    try:
        c = TestClient(web_api.app)
        page = c.get("/")
        assert "ListRight page" in page.text
        assert page.headers["cache-control"] == "no-cache"  # a deploy shows on the next visit, not days later
        assert "immutable" in c.get("/assets/index-abc123.js").headers["cache-control"]  # hashed name: keep it
        monkeypatch.setattr(web_api.pipeline, "choices", lambda: {"CHAIR": {}})
        assert c.get("/choices").json() == {"CHAIR": {}}  # API route still wins over the page
    finally:
        monkeypatch.delenv("LISTRIGHT_WEB")
        importlib.reload(api)


@pytest.mark.parametrize("path", ["/write", "/auth/login", "/auth/register"])
def test_a_huge_json_body_is_refused_before_it_is_read(path):
    client.app.dependency_overrides.clear()  # as a guest
    assert client.post(path, content=b"x" * (api.SMALL_BODY + 1), headers={"Content-Type": "application/json"}).status_code == 413


def test_a_saved_listing_may_carry_a_photo_sized_body():
    r = client.post("/listings", content=b"x" * (api.SMALL_BODY + 1), headers={"Content-Type": "application/json"})
    assert r.status_code == 422  # read and judged as bad JSON, not refused for size
