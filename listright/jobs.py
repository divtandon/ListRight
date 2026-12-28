"""A small job queue on Redis: the web server hands slow model work to a worker.

  API     enqueue() -> job id, returns at once (HTTP 202)
  worker  next_job() moves the id from the queue to a "processing" list (BLMOVE),
          runs it, then finish() / fail() / crashed()
  page    polls GET /jobs/{id} -> queued / running / done (+ result) / failed (+ error)

Reliability: an id is never only in the worker's memory. If the worker dies mid-job the id
is still in "processing", and recover() puts it back when the worker restarts. A crash
(our bug, out of memory) is retried up to MAX_ATTEMPTS times; a seller's mistake (bad
photo, 4xx) is not. After the last try the id goes on the failed list (dead letters),
so a photo that kills the worker every time can't crash-loop it forever.

Each job is a Redis hash job:{id} (status, owner, kind, result or error); the photo
bytes sit in their own key. Everything expires (TTL), so nothing piles up in Redis.
"""

import json
import os
import time
import uuid
from functools import cache

QUEUE = "listright:jobs"
PROCESSING = "listright:processing"
FAILED = "listright:failed"
MAX_ATTEMPTS = 3
FAILED_KEEP = 100      # newest dead letters kept
MAX_WAITING = 20       # more than this and the API says "busy" instead of queueing forever
JOB_TTL_S = 60 * 60    # results kept for an hour
INPUT_TTL_S = 10 * 60  # a photo nobody picked up in 10 minutes is dropped


@cache
def redis_client():
    import redis
    # Reads must wait longer than next_job's blocking BRPOP, or an idle worker times out.
    return redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), socket_timeout=30)


def enqueue(r, owner: int, kind: str, params: dict, data: bytes = b"") -> str | None:
    """Queue a job; None if the queue is full."""
    if r.llen(QUEUE) >= MAX_WAITING:
        return None
    job_id = uuid.uuid4().hex
    key = f"job:{job_id}"
    r.hset(key, mapping={"status": "queued", "owner": owner, "kind": kind, "params": json.dumps(params),
                         "queued_at": time.time()})
    r.expire(key, JOB_TTL_S)
    if data:
        r.set(f"{key}:data", data, ex=INPUT_TTL_S)
    r.lpush(QUEUE, job_id)
    return job_id


def status(r, job_id: str, owner: int) -> dict | None:
    """The job as the page sees it; None if it doesn't exist or belongs to someone else."""
    job = {k.decode(): v.decode() for k, v in r.hgetall(f"job:{job_id}").items()}
    if not job or job.get("owner") != str(owner):
        return None
    out = {"status": job["status"]}
    if "result" in job:
        out["result"] = json.loads(job["result"])
    if "error" in job:
        out["error"] = json.loads(job["error"])
    return out


def next_job(r, timeout_s: int = 5) -> tuple[str, str, dict, bytes] | None:
    """Worker side: wait for a job -> (id, kind, params, data), marked running."""
    raw = r.blmove(QUEUE, PROCESSING, timeout_s, "RIGHT", "LEFT")  # one step: never in neither list
    if raw is None:
        return None
    job_id = raw.decode()
    key = f"job:{job_id}"
    job = r.hgetall(key)
    if not job:  # expired before anyone got to it
        r.lrem(PROCESSING, 0, job_id)
        return None
    if r.hincrby(key, "attempts", 1) > MAX_ATTEMPTS:  # it took the worker down every time
        give_up(r, job_id)
        return None
    r.hset(key, "status", "running")
    data = r.get(f"{key}:data") or b""  # kept until the job ends, so a retry still has the photo
    return job_id, job[b"kind"].decode(), json.loads(job[b"params"]), data


def finish(r, job_id: str, result) -> None:
    r.hset(f"job:{job_id}", mapping={"status": "done", "result": json.dumps(result)})
    _done_with(r, job_id)


def fail(r, job_id: str, code: int, message: str) -> None:
    r.hset(f"job:{job_id}", mapping={"status": "failed", "error": json.dumps({"code": code, "message": message})})
    _done_with(r, job_id)


def crashed(r, job_id: str) -> bool:
    """Our side broke: queue it again (True) or, after the last try, give up (False)."""
    key = f"job:{job_id}"
    if int(r.hgetall(key).get(b"attempts", 0)) < MAX_ATTEMPTS:
        # shortcut: retried at once, no backoff; add a delay if crashes come from an overloaded dependency
        r.hset(key, "status", "queued")
        r.lpush(QUEUE, job_id)          # push first: dying between the two leaves a duplicate, not a lost job
        r.lrem(PROCESSING, 0, job_id)
        return True
    give_up(r, job_id)
    return False


def give_up(r, job_id: str) -> None:
    fail(r, job_id, 500, "something went wrong on our side; please try again")
    r.lpush(FAILED, job_id)
    r.ltrim(FAILED, 0, FAILED_KEEP - 1)


def recover(r) -> int:
    """Worker start: jobs a dead worker left in "processing" go back to the front of the queue.
    shortcut: assumes one worker (the plan: one per machine); with several, give each its own processing list."""
    moved = 0
    while r.lmove(PROCESSING, QUEUE, "LEFT", "RIGHT"):
        moved += 1
    return moved


def failed(r, n: int = 20) -> list[dict]:
    """Newest dead letters, for a person to look at: id, kind, tries, error (photos are gone)."""
    out = []
    for raw in r.lrange(FAILED, 0, n - 1):
        job = {k.decode(): v.decode() for k, v in r.hgetall(f"job:{raw.decode()}").items()}
        if job:  # the hash expires after JOB_TTL_S; the id may outlive it
            out.append({"id": raw.decode(), "kind": job.get("kind"), "attempts": job.get("attempts"),
                        "error": json.loads(job["error"]) if "error" in job else None})
    return out


def _done_with(r, job_id: str) -> None:
    r.delete(f"job:{job_id}:data")
    r.lrem(PROCESSING, 0, job_id)
