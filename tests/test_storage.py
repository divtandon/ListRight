"""Presigned uploads: ownership, size and cleanup (storage itself is checked by hand against SeaweedFS)."""

import pytest
from fastapi import HTTPException

from listright import jobs, storage, worker
from tests.test_jobs import FakeRedis

KEY = "uploads/7/" + "a" * 32


def no_network():
    raise AssertionError("must be refused before talking to storage")


def test_someone_elses_key_is_refused_before_any_request(monkeypatch):
    monkeypatch.setattr(storage, "inside", no_network)
    for key in ["uploads/8/" + "a" * 32, "uploads/7/../8/x", "uploads/7/" + "a" * 31]:
        with pytest.raises(HTTPException) as e:
            storage.check(key, 7, 100)
        assert e.value.status_code == 404


def test_only_photos_get_an_upload_url(monkeypatch):
    monkeypatch.setattr(storage, "_bucket_ready", no_network)
    for ctype, size, code in [("text/html", 10, 415), ("image/jpeg", 0, 413), ("image/jpeg", 101, 413)]:
        with pytest.raises(HTTPException) as e:
            storage.upload_url(7, ctype, size, max_bytes=100)
        assert e.value.status_code == code


class FakeBody:
    def __init__(self, data): self.data = data
    def read(self, n): return self.data[:n]


def test_read_caps_the_bytes_even_if_the_object_was_swapped_after_the_check(monkeypatch):
    class S3:
        def get_object(self, Bucket, Key): return {"Body": FakeBody(b"x" * 500)}
    monkeypatch.setattr(storage, "inside", S3)
    assert storage.read(KEY, 500) == b"x" * 500
    with pytest.raises(HTTPException) as e:
        storage.read(KEY, 100)
    assert e.value.status_code == 413


def test_uploads_off_tells_the_page_to_send_the_photo(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    worker.api.app.dependency_overrides[worker.api.auth.current_user] = lambda: 7
    worker.api.app.dependency_overrides[worker.api.auth.user_or_guest] = lambda: 7
    try:
        assert TestClient(worker.api.app).post("/uploads?content_type=image/jpeg&size=10").json() == {"enabled": False}
    finally:
        worker.api.app.dependency_overrides.clear()


def test_analyze_with_a_key_queues_only_the_key(monkeypatch):
    from fastapi.testclient import TestClient
    r, checked = FakeRedis(), []
    monkeypatch.setattr(worker.api, "QUEUED", True)
    monkeypatch.setattr(jobs, "redis_client", lambda: r)
    monkeypatch.setattr(storage, "enabled", lambda: True)
    monkeypatch.setattr(storage, "check", lambda key, owner, max_bytes: checked.append((key, owner)))
    worker.api.app.dependency_overrides[worker.api.auth.current_user] = lambda: 7
    worker.api.app.dependency_overrides[worker.api.auth.user_or_guest] = lambda: 7
    try:
        res = TestClient(worker.api.app).post(f"/analyze?x=1&y=2&key={KEY}")
    finally:
        worker.api.app.dependency_overrides.clear()
    assert res.status_code == 202 and checked == [(KEY, 7)]
    _, kind, params, data = jobs.next_job(r, 0)
    assert params == {"x": 1, "y": 2, "key": KEY, "choice": None, "more": ""} and data == b""  # no photo bytes through Redis


def test_worker_reads_from_storage_and_deletes_only_when_the_job_has_ended(monkeypatch):
    r, deleted = FakeRedis(), []
    monkeypatch.setattr(storage, "read", lambda key, max_bytes: b"photo")
    monkeypatch.setattr(storage, "delete", deleted.append)

    monkeypatch.setattr(worker.api, "decode_and_analyze", lambda data, x, y, choice, more: {"got": data.decode()})
    ok = jobs.enqueue(r, 7, "analyze", {"x": 1, "y": 2, "key": KEY})
    worker.run_one(r, jobs.next_job(r, 0))
    assert jobs.status(r, ok, 7)["result"] == {"got": "photo"} and deleted == [KEY]

    deleted.clear()
    monkeypatch.setattr(worker.api, "decode_and_analyze", lambda data, x, y, choice, more: 1 / 0)
    crash = jobs.enqueue(r, 7, "analyze", {"x": 1, "y": 2, "key": KEY})
    worker.run_one(r, jobs.next_job(r, 0))
    assert jobs.status(r, crash, 7) == {"status": "queued"} and deleted == []  # the retry needs the photo
    while (job := jobs.next_job(r, 0)):
        worker.run_one(r, job)
    assert deleted == [KEY]  # gone after the last try


class TicketRedis(FakeRedis):
    """FakeRedis plus the sorted-set commands storage.pending uses."""
    def zadd(self, k, mapping): self.hashes.setdefault(k, {}).update(mapping)
    def zrange(self, k, a, b): return [m.encode() for m in self.hashes.get(k, {})]
    def zrem(self, k, m): self.hashes.get(k, {}).pop(m, None)

    def zremrangebyscore(self, k, lo, hi):
        h = self.hashes.get(k, {})
        for m in [m for m, s in h.items() if lo <= s <= hi]:
            del h[m]


def test_unused_upload_urls_count_toward_the_cap(monkeypatch):
    stored = []

    class S3:
        def list_objects_v2(self, Bucket, Prefix, MaxKeys): return {"Contents": [{"Key": k} for k in stored]}
        def generate_presigned_url(self, op, ExpiresIn, Params): return "http://s/" + Params["Key"]
    monkeypatch.setattr(storage, "inside", S3)
    monkeypatch.setattr(storage, "_client", lambda endpoint: S3())
    monkeypatch.setattr(storage, "_bucket_ready", lambda: None)
    monkeypatch.setenv("S3_ENDPOINT", "http://s")
    r = TicketRedis()
    keys = [storage.upload_url(7, "image/jpeg", 10, 100, r)["key"] for _ in range(storage.MAX_PENDING)]
    with pytest.raises(HTTPException) as e:  # nothing uploaded yet: the URLs alone fill the cap
        storage.upload_url(7, "image/jpeg", 10, 100, r)
    assert e.value.status_code == 429
    assert len(r.zrange("uploads:tickets:7", 0, -1)) == storage.MAX_PENDING  # the refused one gave its slot back
    stored.append(keys[0])  # an uploaded photo whose URL is still live counts once, not twice
    assert len(storage.pending(7, r)) == storage.MAX_PENDING
    stored.clear()  # analyzed and deleted: the URLs still count, since they could upload again
    with pytest.raises(HTTPException):
        storage.upload_url(7, "image/jpeg", 10, 100, r)
    r.zremrangebyscore("uploads:tickets:7", 0, float("inf"))  # 5 minutes later every URL has expired
    assert storage.upload_url(7, "image/jpeg", 10, 100, r)["key"]


def test_on_aws_the_app_never_touches_bucket_settings(monkeypatch):
    # The IAM user may only use uploads/; creating the bucket or setting CORS would be refused.
    monkeypatch.setenv("S3_ENDPOINT", "https://s3.us-east-2.amazonaws.com")
    monkeypatch.setattr(storage, "inside", no_network)
    storage._bucket_ready.__wrapped__()
    assert storage.on_aws("https://s3.us-east-2.amazonaws.com/")
    assert not storage.on_aws("http://storage:8333")
    assert not storage.on_aws("http://amazonaws.com.evil:8333")
