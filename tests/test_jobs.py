"""The job queue and worker, against a small in-memory stand-in for Redis."""

from fastapi import HTTPException

from listright import jobs, worker


class FakeRedis:
    """Just the Redis commands jobs.py uses, with Redis's bytes-in, bytes-out behaviour (TTLs ignored)."""

    def __init__(self):
        self.kv, self.hashes, self.lists = {}, {}, {}

    def llen(self, k): return len(self.lists.get(k, []))
    def lpush(self, k, v): self.lists.setdefault(k, []).insert(0, v.encode())
    def lrange(self, k, a, b): return self.lists.get(k, [])[a:b + 1]
    def ltrim(self, k, a, b): self.lists[k] = self.lists.get(k, [])[a:b + 1]
    def lrem(self, k, n, v): self.lists[k] = [x for x in self.lists.get(k, []) if x != v.encode()]

    def lmove(self, src, dst, wherefrom, whereto):
        if not self.lists.get(src):
            return None
        v = self.lists[src].pop(0 if wherefrom == "LEFT" else -1)
        d = self.lists.setdefault(dst, [])
        d.insert(0, v) if whereto == "LEFT" else d.append(v)
        return v

    def blmove(self, src, dst, timeout, wherefrom, whereto): return self.lmove(src, dst, wherefrom, whereto)
    def set(self, k, v, ex=None): self.kv[k] = v
    def get(self, k): return self.kv.get(k)
    def delete(self, k): self.kv.pop(k, None)
    def expire(self, k, s): pass
    def hgetall(self, k): return {a.encode(): str(b).encode() for a, b in self.hashes.get(k, {}).items()}

    def hset(self, k, key=None, value=None, mapping=None):
        self.hashes.setdefault(k, {}).update(mapping or {key: value})

    def hincrby(self, k, key, n):
        h = self.hashes.setdefault(k, {})
        h[key] = int(h.get(key, 0)) + n
        return h[key]


def test_job_goes_queued_running_done_and_only_its_owner_sees_it(monkeypatch):
    r = FakeRedis()
    job_id = jobs.enqueue(r, owner=7, kind="analyze", params={"x": 3, "y": 4}, data=b"photo")
    assert jobs.status(r, job_id, 7) == {"status": "queued"}
    assert jobs.status(r, job_id, 8) is None  # someone else's job looks like it doesn't exist

    seen = {}
    monkeypatch.setattr(worker.api, "decode_and_analyze", lambda data, x, y, choice, more: seen.update(data=data, xy=(x, y), choice=choice) or {"ok": 1})
    job = jobs.next_job(r, timeout_s=0)
    assert jobs.status(r, job_id, 7) == {"status": "running"}
    worker.run_one(r, job)
    assert seen == {"data": b"photo", "xy": (3, 4), "choice": None}
    assert jobs.status(r, job_id, 7) == {"status": "done", "result": {"ok": 1}}
    assert r.get(f"job:{job_id}:data") is None  # the photo isn't kept after it's read


def test_bad_photo_becomes_a_readable_error_and_a_crash_a_generic_one(monkeypatch):
    r = FakeRedis()

    def bad(data, x, y, choice=None, more=""): raise HTTPException(422, "tap is outside the photo")
    monkeypatch.setattr(worker.api, "decode_and_analyze", bad)
    a = jobs.enqueue(r, 1, "analyze", {"x": 0, "y": 0}, b"x")
    worker.run_one(r, jobs.next_job(r, 0))
    assert jobs.status(r, a, 1)["error"] == {"code": 422, "message": "tap is outside the photo"}

    monkeypatch.setattr(worker.api, "decode_and_analyze", lambda *a: 1 / 0)
    b = jobs.enqueue(r, 1, "analyze", {"x": 0, "y": 0}, b"x")
    for _ in range(jobs.MAX_ATTEMPTS):
        worker.run_one(r, jobs.next_job(r, 0))
    err = jobs.status(r, b, 1)["error"]
    assert err["code"] == 500 and "division" not in err["message"]  # internals stay in the log


def test_full_queue_refuses_instead_of_growing(monkeypatch):
    r = FakeRedis()
    monkeypatch.setattr(jobs, "MAX_WAITING", 2)
    assert jobs.enqueue(r, 1, "write", {}) and jobs.enqueue(r, 1, "write", {})
    assert jobs.enqueue(r, 1, "write", {}) is None


def test_api_queues_when_redis_is_configured(monkeypatch):
    from fastapi.testclient import TestClient
    r = FakeRedis()
    monkeypatch.setattr(worker.api, "QUEUED", True)
    monkeypatch.setattr(jobs, "redis_client", lambda: r)
    worker.api.app.dependency_overrides[worker.api.auth.current_user] = lambda: 5
    try:
        client = TestClient(worker.api.app)
        res = client.post("/write", json={"category_id": "54235", "details": {"Color": "Black"}})
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        assert client.get(f"/jobs/{job_id}").json() == {"status": "queued"}
        assert client.get("/jobs/nope").status_code == 404
    finally:
        worker.api.app.dependency_overrides.clear()


def test_crash_is_retried_with_the_photo_then_lands_on_the_failed_list(monkeypatch):
    r = FakeRedis()
    calls = []

    def flaky(data, x, y, choice=None, more=""):
        calls.append(data)
        raise MemoryError
    monkeypatch.setattr(worker.api, "decode_and_analyze", flaky)
    job_id = jobs.enqueue(r, 1, "analyze", {"x": 0, "y": 0}, b"photo")
    worker.run_one(r, jobs.next_job(r, 0))
    assert jobs.status(r, job_id, 1) == {"status": "queued"}  # back in line, not failed
    while (job := jobs.next_job(r, 0)):
        worker.run_one(r, job)
    assert calls == [b"photo"] * jobs.MAX_ATTEMPTS  # every try had the photo
    assert jobs.status(r, job_id, 1)["status"] == "failed"
    assert [f["id"] for f in jobs.failed(r)] == [job_id] and jobs.failed(r)[0]["attempts"] == "3"
    assert r.llen(jobs.PROCESSING) == 0 and r.get(f"job:{job_id}:data") is None


def test_seller_mistake_is_not_retried(monkeypatch):
    r = FakeRedis()

    def bad(data, x, y, choice=None, more=""): raise HTTPException(422, "tap is outside the photo")
    monkeypatch.setattr(worker.api, "decode_and_analyze", bad)
    job_id = jobs.enqueue(r, 1, "analyze", {"x": 0, "y": 0}, b"x")
    worker.run_one(r, jobs.next_job(r, 0))
    assert jobs.status(r, job_id, 1)["status"] == "failed" and jobs.failed(r) == [] and r.llen(jobs.QUEUE) == 0


def test_job_of_a_dead_worker_is_recovered_and_a_poison_job_gives_up():
    r = FakeRedis()
    job_id = jobs.enqueue(r, 1, "analyze", {"x": 0, "y": 0}, b"x")
    for _ in range(jobs.MAX_ATTEMPTS):
        assert jobs.next_job(r, 0)        # the worker takes it ... and dies (no finish/fail)
        assert jobs.recover(r) == 1       # restart: back in the queue
    assert jobs.next_job(r, 0) is None    # 4th pickup: it killed the worker 3 times
    assert jobs.status(r, job_id, 1)["status"] == "failed" and jobs.failed(r)[0]["id"] == job_id
