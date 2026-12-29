"""The worker: takes jobs off the Redis queue and runs the models (cut-out, SigLIP, writer).

Run one per machine (the models use every CPU core): python -m listright.worker
Jobs that failed after every retry:                    python -m listright.worker --failed
The web server stays responsive because it never runs a model itself.
"""

import json
import logging
import sys
import time

from fastapi import HTTPException
from redis.exceptions import RedisError

from listright import api, cutout, describe, embed, jobs, pipeline, storage, write_listing

log = logging.getLogger("listright")


def run_one(r, job) -> None:
    job_id, kind, params, data = job
    queued_at = float(r.hgetall(f"job:{job_id}").get(b"queued_at", 0)) or time.time()
    start = time.time()
    key = params.get("key")  # photo uploaded straight to storage instead of passed through Redis
    ended = True             # False only while a crashed job waits for its retry (it still needs the photo)
    try:
        if kind == "analyze":
            if key:
                data = storage.read(key, api.MAX_BYTES)
            result = api.decode_and_analyze(data, params["x"], params["y"], params.get("choice"), params.get("more", ""))
        elif kind == "write":
            result = api.write_listing(api.WriteRequest(**params))
        else:
            raise HTTPException(400, f"unknown job kind {kind!r}")
        jobs.finish(r, job_id, result)
        # wait_ms growing while run_ms stays flat = one worker isn't enough
        log.info("job done", extra={"fields": {"job": job_id, "kind": kind,
                                               "wait_ms": round(1000 * (start - queued_at)),
                                               "run_ms": round(1000 * (time.time() - start))}})
    except HTTPException as e:  # a bad photo or value: the seller sees the message
        jobs.fail(r, job_id, e.status_code, str(e.detail))
    except Exception:
        retrying = jobs.crashed(r, job_id)
        ended = not retrying
        log.exception("job crashed", extra={"fields": {"job": job_id, "kind": kind, "retrying": retrying}})
    finally:
        if key and ended:
            try:
                storage.delete(key)
            except Exception:  # never let cleanup break the worker loop
                log.exception("could not delete upload", extra={"fields": {"key": key}})


def warm_up() -> dict:
    """Load the models before the first job (measured 25 Dec: the first photo took ~6 s longer)."""
    t: dict[str, int] = {}
    for name, load in (("sam", cutout._sam), ("siglip", embed._siglip), ("florence", describe._florence),
                       ("writer", write_listing._llm)):
        with pipeline.timed(t, name):
            load()
    return t


def main() -> None:
    r = jobs.redis_client()
    if "--failed" in sys.argv:
        for job in jobs.failed(r):
            print(json.dumps(job))
        return
    log.info("worker ready", extra={"fields": {"queue": jobs.QUEUE, "load_ms": warm_up(),
                                               "recovered": jobs.recover(r)}})
    while True:
        try:
            job = jobs.next_job(r)
        except RedisError:  # Redis restarting, network blip
            log.exception("queue unreachable; retrying")
            time.sleep(2)
            continue
        if job:
            run_one(r, job)


if __name__ == "__main__":
    main()
