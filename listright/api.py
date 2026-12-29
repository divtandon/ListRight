"""HTTP API for the web page.

    POST /analyze?x=..&y=..   body = the photo (JPEG/PNG bytes), x,y = where the seller tapped
    GET  /health              is the API up and can it reach Postgres?

Run locally: uvicorn listright.api:app --port 8000   (docs at http://localhost:8000/docs)
"""

import asyncio
import base64
import threading
from collections import defaultdict, deque
import io
import json
import logging
import math
import os
import time
import uuid
from typing import Annotated
from dataclasses import asdict, fields, is_dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sqlalchemy import insert, select, text
from starlette.concurrency import run_in_threadpool

from listright import auth, ebay, jobs, pipeline, storage
from listright.db import SavedListing, engine
from listright.retrieve import by_ids, rows_db, similar_db

MAX_BYTES = 15 * 2**20      # a 12 MP phone JPEG is 3-6 MB
MAX_PIXELS = 25_000_000     # 24 MP phones fit; read from the header before decoding: a tiny file can claim a huge image


class JsonFormatter(logging.Formatter):
    """One JSON object per line, so logs can be searched by field (path, status, ms...)."""

    def format(self, record):
        entry = {"time": self.formatTime(record), "level": record.levelname, "msg": record.getMessage()}
        entry |= getattr(record, "fields", {})
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry)


log = logging.getLogger("listright")
_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)
log.propagate = False

app = FastAPI(title="ListRight")
SMALL_BODY = 64 * 2**10                   # JSON: log in, write a title
BIG_BODY_PATHS = {"/analyze", "/listings"}  # a photo, or a saved listing with its cut-out


class BodyLimit:
    """Stop reading any request body once it passes its route's limit (413), whatever Content-Length says.
    Without it, a guest could post a huge JSON body to /write and the server would read all of it first."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit, seen = (MAX_BYTES if scope["path"] in BIG_BODY_PATHS else SMALL_BODY), 0

        async def limited():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise HTTPException(413, f"request is larger than {limit:,} bytes")
            return message
        await self.app(scope, limited, send)


app.add_middleware(BodyLimit)
# Only the web page's own address may call the API from a browser (comma-separated list)
# Credentials on: the login cookie must reach /auth/refresh from the dev page on another port.
app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Authorization"],
                   allow_credentials=True,
                   allow_origins=os.getenv("LISTRIGHT_ORIGINS", "http://localhost:5173").split(","))
app.include_router(auth.router)
# One analysis at a time: the models use every CPU core anyway, and it caps memory (a 25 MP photo peaks near 1 GB)
busy = asyncio.Semaphore(1)
db = engine()
# With REDIS_URL set, model work goes to the worker (python -m listright.worker) and the page polls /jobs/{id};
# without it, it runs inside this process (tests, quick local runs).
QUEUED = bool(os.getenv("REDIS_URL"))


def queue(user: int, kind: str, params: dict, data: bytes = b""):
    job_id = jobs.enqueue(jobs.redis_client(), user, kind, params, data)
    if job_id is None:
        raise HTTPException(503, "busy with other photos; try again in a minute")
    return JSONResponse({"job_id": job_id}, status_code=202)


@app.get("/jobs/{job_id}")
def job(job_id: str, user: int = Depends(auth.user_or_guest)):
    found = jobs.status(jobs.redis_client(), job_id[:64], user)
    if found is None:
        raise HTTPException(404, "no such job (results are kept for an hour)")
    return found


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id, start = uuid.uuid4().hex[:12], time.perf_counter()
    response = await call_next(request)
    log.info("request", extra={"fields": {
        "id": request_id, "method": request.method, "path": request.url.path,
        "status": response.status_code, "ms": round(1000 * (time.perf_counter() - start))}})
    response.headers["X-Request-ID"] = request_id
    # Built files have the content hash in their name, so they can be kept; the page that names them
    # must be re-checked every visit, or browsers keep showing an old version after a deploy.
    if request.url.path.startswith("/assets/"):
        response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    elif response.headers.get("content-type", "").startswith("text/html"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/health")
def health():
    try:
        with db.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        log.exception("health: database unreachable")
        raise HTTPException(503, "database unreachable")
    return {"status": "ok", "db": "ok"}


@app.post("/uploads")
def uploads(content_type: str = Query(max_length=40), size: int = Query(gt=0),
            user: int = Depends(auth.current_user)):
    """A presigned URL for the browser to PUT one photo straight to storage (see storage.py)."""
    if not storage.enabled():
        return {"enabled": False}  # the page sends the photo to /analyze instead
    return storage.upload_url(user, content_type, size, MAX_BYTES, jobs.redis_client() if QUEUED else None)


SAMPLE = Path(__file__).with_name("sample.jpg")  # ABO product B07JNRNTYJ pasted into another ABO photo (CC BY 4.0)


@app.get("/sample.jpg")
def sample_photo():
    return FileResponse(SAMPLE, media_type="image/jpeg")


# Up to 8 extra taps, "x,y,label" joined by ";" (label 1 = part of the item, 0 = not).
MORE_TAPS = r"^(\d{1,5},\d{1,5},[01](;\d{1,5},\d{1,5},[01]){0,7})?$"


@app.post("/analyze")
async def analyze(request: Request, x: int = Query(ge=0), y: int = Query(ge=0),
                  key: str | None = Query(default=None, max_length=100), sample: bool = False,
                  choice: int | None = Query(default=None, ge=0, le=2),  # one of SAM's 3 outlines, picked by the seller
                  more: str = Query(default="", pattern=MORE_TAPS),  # the seller's extra taps: "x,y,1;x,y,0"
                  user: int = Depends(auth.user_or_guest)):
    # shortcut: guests are capped only by the queue limit (503 when full); add a per-IP limit if the Space is abused
    if sample:  # the server's own photo: anyone may try it, any body is ignored
        data = SAMPLE.read_bytes()
    elif user == auth.GUEST:
        raise HTTPException(401, "please log in to use your own photo")
    elif key is not None:  # photo already in storage: check it without downloading, queue only the key
        if not storage.enabled():
            raise HTTPException(400, "uploads are off on this server; send the photo in the body")
        await run_in_threadpool(storage.check, key, user, MAX_BYTES)
        if QUEUED:
            return queue(user, "analyze", {"x": x, "y": y, "key": key, "choice": choice, "more": more})
        data = await run_in_threadpool(storage.read, key, MAX_BYTES)
        storage.delete(key)
    else:
        data = await read_body(request)
    if QUEUED:
        return queue(user, "analyze", {"x": x, "y": y, "choice": choice, "more": more}, data)
    if busy.locked():
        raise HTTPException(503, "busy with another photo; try again in a few seconds")
    async with busy:
        return await run_in_threadpool(decode_and_analyze, data, x, y, choice, more)  # off the event loop: ~6 s of CPU work


async def read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():  # stop reading once over the limit, instead of trusting Content-Length
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, f"photo is larger than {MAX_BYTES // 2**20} MB")
    return bytes(body)


@app.get("/choices")
def choices():
    """eBay's values per category, for the page's pickers."""
    return pipeline.choices()


Short = Annotated[str, Field(max_length=40)]   # an aspect name or product id
Value = Annotated[str, Field(max_length=100)]  # an eBay value


CategoryId = Annotated[str, Field(pattern=r"^\d{1,9}$")]  # an eBay leaf category id


LOOKUPS_PER_WINDOW, LOOKUP_WINDOW_S = 60, 600  # per visitor: plenty for typing, too few to drain eBay's quota
_lookups: dict[str, deque] = defaultdict(deque)
_lookups_lock = threading.Lock()


def lookup_allowed(ip: str, now: float | None = None) -> bool:
    """shortcut: in-memory, per server process, like the login limit; move to Redis with several servers."""
    now = now or time.time()
    with _lookups_lock:
        q = _lookups[ip]
        while q and q[0] < now - LOOKUP_WINDOW_S:
            q.popleft()
        if len(q) >= LOOKUPS_PER_WINDOW:
            return False
        q.append(now)
        return True


@app.get("/categories")
def find_categories(request: Request, q: str = Query(min_length=1, max_length=100),
                    user: int = Depends(auth.user_or_guest)):
    """eBay's categories for a few words ("x-wing lamp"), best first: the page asks as the seller types.
    Guests may ask too (the sample needs it): each visitor is capped, and ebay.py caps the whole day."""
    if not lookup_allowed(auth.client_ip(request)):
        return list(ebay.search_names(q))  # over the limit: the offline list, no eBay call
    return list(ebay.suggest(q))


class DetailsRequest(BaseModel):
    category_id: CategoryId
    vector: list[float] = Field(min_length=768, max_length=768)  # the cut-out's vector, as /analyze returned it


@app.post("/details")
async def details(req: DetailsRequest, request: Request, user: int = Depends(auth.user_or_guest)):
    """The details eBay accepts for the chosen category, with ListRight's picks from the photo."""
    if not lookup_allowed(auth.client_ip(request)):  # may ask eBay: same per-visitor cap as /categories
        raise HTTPException(429, "too many lookups; try again in a few minutes")
    if req.category_id not in ebay.categories():
        raise HTTPException(422, "not an eBay leaf category")
    vec = np.asarray(req.vector, np.float32)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(vec).all() or norm == 0:
        raise HTTPException(422, "vector must be finite and not all zeros")
    # SigLIP runs here (once per category: its value vectors are cached), so it waits its turn like /analyze.
    # shortcut: with the Redis queue on, this still runs in the API process, not the worker.
    if busy.locked():
        raise HTTPException(503, "busy with another photo; try again in a few seconds")
    async with busy:
        try:
            return plain(await run_in_threadpool(pipeline.details_for, req.category_id, vec / norm))
        except ebay.Unavailable:
            raise HTTPException(503, "eBay's details for this category can't be fetched right now; try again soon")


class WriteRequest(BaseModel):
    category_id: CategoryId
    details: dict[Short, Value] = Field(default_factory=dict, max_length=20)  # aspect -> value the seller confirmed
    match_ids: list[Short] = Field(default_factory=list, max_length=5)        # similar products /analyze returned
    item: Value = ""  # the seller's words for what it is ("x-wing lamp"), from the "What is it?" box


@app.post("/write")
async def write(req: WriteRequest, request: Request, user: int = Depends(auth.user_or_guest)):
    if not lookup_allowed(auth.client_ip(request)):  # may ask eBay for the category's details
        raise HTTPException(429, "too many lookups; try again in a few minutes")
    if req.category_id not in ebay.categories():
        raise HTTPException(422, "not an eBay leaf category")
    if QUEUED:
        return queue(user, "write", req.model_dump())
    if busy.locked():
        raise HTTPException(503, "busy with another photo; try again in a few seconds")
    async with busy:
        return await run_in_threadpool(write_listing, req)  # ~5 s of LLM work


def write_listing(req: WriteRequest) -> dict:
    start = time.perf_counter()
    try:
        rows = catalog_rows()
        draft = pipeline.write_for(req.category_id, req.details, by_ids(req.match_ids, rows=rows), rows=rows,
                                   item=req.item)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except ebay.Unavailable:
        raise HTTPException(503, "eBay's details for this category can't be fetched right now; try again soon")
    log.info("wrote", extra={"fields": {"category": req.category_id, "confirmed": len(req.details),
                                        "fallback": draft.used_fallback, "rejected": len(draft.rejected),
                                        "ms": round(1000 * (time.perf_counter() - start))}})
    return plain(draft)


def decode_and_analyze(data: bytes, x: int, y: int, choice: int | None = None, more: str = "") -> dict:
    image = decode(data)
    h, w = image.shape[:2]
    taps = parse_taps(more)
    for tx, ty in [(x, y)] + [(a, b) for a, b, _ in taps]:
        if tx >= w or ty >= h:
            raise HTTPException(422, f"tap ({tx}, {ty}) is outside the {w}x{h} photo")
    return analyze_photo(image, x, y, choice, taps)


def parse_taps(more: str) -> tuple[tuple[int, int, int], ...]:
    return tuple(tuple(int(v) for v in t.split(",")) for t in more.split(";") if t)


def decode(data: bytes) -> np.ndarray:
    """Photo bytes -> BGR array. One parser (Pillow) both checks the size and decodes,
    so a file can't look small to the check and huge to the decoder."""
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > MAX_PIXELS:
                raise HTTPException(413, f"photo has {im.width * im.height:,} pixels; the limit is {MAX_PIXELS:,}")
            rgb = ImageOps.exif_transpose(im).convert("RGB")  # turn phone photos upright
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, "body must be a JPEG or PNG photo")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


@cache
def catalog_rows() -> list[dict]:
    """The catalog's text fields from Postgres, read once (6,363 rows, a few MB)."""
    with db.connect() as conn:
        return rows_db(conn)


def search(vec, k, category):
    with db.connect() as conn:  # only held for the query, not for the whole 6 s pipeline
        return similar_db(vec, conn, k, category)


def analyze_photo(image: np.ndarray, x: int, y: int, choice: int | None = None, more: tuple = ()) -> dict:
    timings: dict[str, int] = {}
    listing = pipeline.run(image, x, y, search=search, write_draft=False, timings=timings, choice=choice, more=more)
    out = plain({f.name: getattr(listing, f.name) for f in fields(listing) if f.name not in ("cutout", "outlines")})
    out["cutout_jpeg"] = jpeg64(listing.cutout, 90)
    out["outlines"] = [{"index": i, "jpeg": jpeg64(small, 80)} for i, small in listing.outlines]
    log.info("analyzed", extra={"fields": {
        "category": listing.category.value, "problems": [p.code for p in listing.problems], "ms": timings}})
    return out


def jpeg64(bgr: np.ndarray, quality: int) -> str | None:
    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(jpg.tobytes()).decode() if ok else None


def plain(obj):
    """Dataclasses -> dicts, NumPy floats -> float, inf/nan -> None (JSON has no infinity)."""
    if is_dataclass(obj):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj



class SaveRequest(BaseModel):
    category: str = Field(max_length=100)  # the eBay category's name
    title: str = Field(max_length=200)
    description: str = Field(max_length=5000)
    predicted: dict[Short, Value | None] = Field(default_factory=dict, max_length=20)  # what ListRight filled in
    final: dict[Short, Value] = Field(default_factory=dict, max_length=20)              # what the seller kept
    photo_jpeg: str | None = Field(default=None, max_length=12_000_000)  # the cut-out, base64, as /analyze sent it


THUMB_SIDE = 480


# Two thumbnails at a time at most; more get "busy" instead of piling up decodes in memory
thumbs = threading.BoundedSemaphore(2)


def thumbnail(b64: str) -> bytes:
    """Base64 photo from the page -> small JPEG. Decoding and re-encoding means only real
    pixels get stored, never whatever else the bytes contained."""
    try:
        data = base64.b64decode(b64, validate=True)
    except ValueError:
        raise HTTPException(422, "photo_jpeg must be base64")
    if not thumbs.acquire(blocking=False):
        raise HTTPException(503, "busy saving other listings; try again in a few seconds")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > MAX_PIXELS:
                raise HTTPException(413, f"photo has {im.width * im.height:,} pixels; the limit is {MAX_PIXELS:,}")
            im.draft("RGB", (THUMB_SIDE, THUMB_SIDE))  # JPEG: decode at 1/2-1/8 size, not full size
            small = ImageOps.exif_transpose(im).convert("RGB")
            small.thumbnail((THUMB_SIDE, THUMB_SIDE))
            out = io.BytesIO()
            small.save(out, "JPEG", quality=85)
            return out.getvalue()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, "photo_jpeg must be a JPEG or PNG photo")
    finally:
        thumbs.release()


@app.post("/listings")
def save_listing(req: SaveRequest, user: int = Depends(auth.current_user)):
    """Save a finished listing. predicted vs final is the user-study record: which details
    ListRight got right, which the seller changed, and which it left for the seller."""
    photo = thumbnail(req.photo_jpeg) if req.photo_jpeg else None  # before the transaction: no connection held while decoding
    with db.begin() as conn:
        listing_id = conn.execute(insert(SavedListing).values(user_id=user, photo=photo,
                                                              **req.model_dump(exclude={"photo_jpeg"}))
                                  .returning(SavedListing.id)).scalar_one()
    kept = sum(req.final.get(a) == v for a, v in req.predicted.items() if v)
    log.info("saved", extra={"fields": {"user": user, "category": req.category, "kept": kept,
                                        "predicted": sum(1 for v in req.predicted.values() if v)}})
    return {"id": listing_id}


@app.get("/listings")
def my_listings(user: int = Depends(auth.current_user)):
    """The logged-in seller's listings, newest first (only their own)."""
    with db.connect() as conn:
        rows = conn.execute(select(SavedListing.id, SavedListing.created_at, SavedListing.category,
                                   SavedListing.title, SavedListing.description, SavedListing.final,
                                   SavedListing.photo)
                            .where(SavedListing.user_id == user).order_by(SavedListing.id.desc()).limit(100))
        # shortcut: thumbnails (~30 KB each) ride inside the list; serve them from their own URL if lists get long
        return [{**r._mapping, "created_at": r.created_at.isoformat(),
                 "photo": base64.b64encode(r.photo).decode() if r.photo else None} for r in rows]

# The built web page (npm run build -> frontend/dist), served from the same address as the API,
# so one container is the whole app. Mounted last: /analyze, /write... are matched first.
WEB_DIR = Path(os.getenv("LISTRIGHT_WEB", Path(__file__).resolve().parents[1] / "frontend" / "dist"))
if (WEB_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
