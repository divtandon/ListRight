"""Photo uploads straight from the browser to S3-compatible storage (SeaweedFS locally).

  page    POST /uploads -> a presigned PUT URL (5 min) for uploads/<user id>/<random>
  page    PUT photo -> storage directly; the API never handles the bytes
  page    POST /analyze?x&y&key -> API checks owner + size (HEAD, no download), queues the key
  worker  read(key) -> bytes; delete(key) once the job has ended

A presigned URL is a normal S3 URL plus a signature over (method, bucket, key, content type,
expiry) made with our secret key: storage checks the signature, so the browser can upload one
file without ever holding a key. Signing is offline maths (no network), so the API can sign for
the address the *browser* uses (S3_PUBLIC_ENDPOINT, localhost:8333) even when it reaches storage
itself at another one (S3_ENDPOINT, storage:8333): the host is part of the signature.

The same boto3 code works against AWS S3 (S3_ENDPOINT=https://s3.<region>.amazonaws.com, plus
S3_REGION, S3_BUCKET and the keys). On AWS the bucket, CORS and lifecycle rule are set once in
the console: the app's IAM user may only put/get/delete/list under uploads/, nothing else.
Off when S3_ENDPOINT isn't set: the page then sends the photo to /analyze as before.
"""

import os
import re
import time
import uuid
from functools import cache

from fastapi import HTTPException

BUCKET = os.getenv("S3_BUCKET", "listright-uploads")
URL_TTL_S = 5 * 60
PHOTO_TYPES = {"image/jpeg", "image/png"}
# Uploads per user: stored photos + URLs still valid. A URL counts until it expires, even after
# its photo is analyzed (it could upload again). 10 in 5 minutes is far above a real seller's pace.
MAX_PENDING = 10
EXPIRE_DAYS = 1        # never-analyzed uploads are deleted by storage itself


def enabled() -> bool:
    return bool(os.getenv("S3_ENDPOINT"))


@cache
def _client(endpoint: str):
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3", endpoint_url=endpoint, region_name=os.getenv("S3_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY", "listright"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY", "listright-dev-only"),
        # AWS: bucket.s3.<region>.amazonaws.com; SeaweedFS has no per-bucket hostnames, so storage:8333/bucket
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual" if on_aws(endpoint) else "path"}))


def on_aws(endpoint: str) -> bool:
    return endpoint.rstrip("/").endswith(".amazonaws.com")


def inside():
    """Client for the API and worker (they reach storage on the Docker network)."""
    return _client(os.environ["S3_ENDPOINT"])


@cache
def _bucket_ready() -> None:
    """Create the bucket and let the page's origin PUT to it (CORS), once per process.
    Skipped on AWS: set in the console, and the app's key isn't allowed to change bucket settings."""
    if on_aws(os.environ["S3_ENDPOINT"]):
        return
    s3 = inside()
    if BUCKET not in {b["Name"] for b in s3.list_buckets().get("Buckets", [])}:
        s3.create_bucket(Bucket=BUCKET)
    origins = os.getenv("LISTRIGHT_ORIGINS", "http://localhost:8000,http://localhost:5173").split(",")
    s3.put_bucket_cors(Bucket=BUCKET, CORSConfiguration={"CORSRules": [
        {"AllowedOrigins": origins, "AllowedMethods": ["PUT"], "AllowedHeaders": ["Content-Type"], "MaxAgeSeconds": 3600}]})
    s3.put_bucket_lifecycle_configuration(Bucket=BUCKET, LifecycleConfiguration={"Rules": [
        {"ID": "expire-uploads", "Status": "Enabled", "Filter": {"Prefix": "uploads/"}, "Expiration": {"Days": EXPIRE_DAYS}}]})


def pending(owner: int, r=None) -> set[str]:
    """This user's uploads: stored objects plus URLs handed out in the last URL_TTL_S (any
    live URL can still create an object, used or not). A set of key names, so a URL whose
    photo is already stored counts once. r: Redis, where handed-out URLs are remembered."""
    keys = {o["Key"] for o in inside().list_objects_v2(
        Bucket=BUCKET, Prefix=f"uploads/{owner}/", MaxKeys=2 * MAX_PENDING).get("Contents", [])}
    if r is not None:
        tickets = f"uploads:tickets:{owner}"
        r.zremrangebyscore(tickets, 0, time.time())  # score = when the URL expires
        keys |= {k.decode() for k in r.zrange(tickets, 0, -1)}
    return keys


def upload_url(owner: int, content_type: str, size: int, max_bytes: int, r=None) -> dict:
    """size is signed into the URL (Content-Length), so storage refuses any other size (tested: 403)."""
    if content_type not in PHOTO_TYPES:
        raise HTTPException(415, "photo must be a JPEG or PNG")
    if not 0 < size <= max_bytes:
        raise HTTPException(413, f"photo is larger than {max_bytes // 2**20} MB")
    _bucket_ready()
    key = f"uploads/{owner}/{uuid.uuid4().hex}"
    tickets = f"uploads:tickets:{owner}"
    if r is not None:  # reserve first, then count: two requests at once can't both squeeze past the cap
        r.zadd(tickets, {key: time.time() + URL_TTL_S})
        r.expire(tickets, URL_TTL_S)
    if len(pending(owner, r) | {key}) > MAX_PENDING:
        if r is not None:
            r.zrem(tickets, key)
        raise HTTPException(429, "too many photos uploaded in the last few minutes; try again shortly")
    public = _client(os.getenv("S3_PUBLIC_ENDPOINT", os.environ["S3_ENDPOINT"]))
    url = public.generate_presigned_url("put_object", ExpiresIn=URL_TTL_S, Params={
        "Bucket": BUCKET, "Key": key, "ContentType": content_type, "ContentLength": size})
    return {"enabled": True, "url": url, "key": key, "headers": {"Content-Type": content_type}}


def check(key: str, owner: int, max_bytes: int) -> None:
    """Before queueing: the key is this user's and the photo isn't too big. A presigned PUT
    can't cap the size, so it's checked here from the stored object's metadata (no download)."""
    if not re.fullmatch(rf"uploads/{owner}/[0-9a-f]{{32}}", key):
        raise HTTPException(404, "no such upload")  # someone else's key looks like a missing one
    from botocore.exceptions import ClientError
    try:
        size = inside().head_object(Bucket=BUCKET, Key=key)["ContentLength"]
    except ClientError:
        raise HTTPException(404, "no such upload; it may have expired")
    if size > max_bytes:
        delete(key)
        raise HTTPException(413, f"photo is larger than {max_bytes // 2**20} MB")


def read(key: str, max_bytes: int) -> bytes:
    """The cap is enforced on the bytes read, not just in check(): the URL stays valid for 5 minutes,
    so the object could be replaced after check() looked at it."""
    data = inside().get_object(Bucket=BUCKET, Key=key)["Body"].read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"photo is larger than {max_bytes // 2**20} MB")
    return data


def delete(key: str) -> None:
    inside().delete_object(Bucket=BUCKET, Key=key)
