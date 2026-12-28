# Walkthrough: what was built on 25 Dec, and how to explain it

For each piece: what it does, how it works (through Python where the code isn't Python),
the one line for a whiteboard, and the questions an interviewer is likely to ask.

---

## 1. Titles are a formula; the LLM writes only the description

**File:** `listright/write_listing.py` → `write()`, `build_prompt()`, `fallback()`

**What:** title = `Color + Material + Type` from details the seller confirmed. The LLM gets the
fixed title, the facts and 5 similar products' titles (RAG), and returns `{"description": ...}`.
Each sentence goes through `title_check.check()`. Sentences with an unconfirmed fact are cut.
If no sentence survives, it tries once more, telling the model what it got wrong, and after
that it uses `"<title>. See photos for details."`.

**Why:** the eval (`scripts/writer_eval.py`, 20 products) showed the 0.8B model put unconfirmed
words in 12/20 titles, and the 2B model in 10/20 while running 40% slower. A bigger model
didn't fix it, so the title stopped coming from the LLM. Now 0/20, at 3.2 s per item.

**Whiteboard line:** "The part buyers search on is built by rules from confirmed facts. The
part they read is written by the model and fact-checked sentence by sentence."

**Questions:**
- *Isn't that just a template?* For the title, yes, on purpose: eBay recommends that word order,
  and a template can't invent anything. The LLM still writes the description using RAG examples.
- *What does the fact check miss?* Descriptive phrases it has no word list for ("with a low back").
  It only knows eBay values, catalog colors and materials, brand names and claim words. See failure-modes §4.

---

## 2. Measuring the cut-out with pasted photos

**Files:** `scripts/make_pasted_photos.py`, `scripts/mask_eval.py`

**What:** phone photos don't come with a true outline. Catalog photos do: the item sits on
white, so `mask = all channels <= 240`. Paste that item onto a room photo and you have a
messy photo with a known answer. The tap is the point deepest inside the item, found with
`cv2.distanceTransform`: each pixel gets its distance to the nearest edge, and you take the
argmax. A seller taps the middle, never a gap between legs.

**IoU** (intersection over union):
```python
iou = (pred & truth).sum() / (pred | truth).sum()   # 1.0 perfect, 0 no overlap
```

**What it found:** the cleanup step made masks worse (median 0.94 before cleanup, 0.87 after). It
kept only the biggest blob, which dropped the other jars in a set, and filled every hole,
which filled the space between stool legs. Fixed `clean_mask`:
- keep every blob at least 5% the size of the biggest one;
- fill a hole only if it's under 2% of the item (glare);
- a "hole" is a background blob that doesn't touch the image edge (`connectedComponentsWithStats` on the inverted mask).

Result: 0.94, and jars back from 0.54 to 0.89.

**Also found:** a bug in the test set. Two products share one photo, so the second overwrote the
first's files and gave two fake IoU 0 rows. Always look at your worst cases before trusting the average.

**Whiteboard line:** "No labels for phone photos, so I made photos with known answers. That
eval caught a bug in my own cleanup step."

**Questions:**
- *Isn't pasting too easy?* Yes, it's an upper bound: no shadows, crisp edges. The 50 phone photos are the real test.
- *Why IoU and not accuracy?* Accuracy counts background pixels, and a mask of all background
  scores high on a small item. IoU only counts the item.

---

## 3. Raw photo vs cut-out (the headline number)

**Command:** `python -m listright.eval data/eval/pasted/labels.csv` (existing eval, new photos)

Category with the trained picker: **58.9% raw → 92.5% after the cut-out** on 160 held-out
products. 10 of the 12 remaining mistakes had a bad cut-out, usually one that also took the
sofa the pillow was lying on.

**Whiteboard line:** "The cut-out is worth 34 points of accuracy, and the remaining errors mostly
start in the cut-out, so that's where the next fix goes."

---

## 4. A queue that doesn't lose jobs

**Files:** `listright/jobs.py`, `listright/worker.py`

**Python picture:** think of Redis lists as two `collections.deque`s shared by all processes:
`queue` and `processing`.

```python
# before: the id existed only in the worker's memory while it ran
job_id = queue.pop()                      # BRPOP; the worker dies here -> job lost

# now: one atomic step moves it to the other list (BLMOVE)
job_id = queue.pop(); processing.appendleft(job_id)   # Redis does both as one step
...run...
processing.remove(job_id)                 # LREM, only when it's finished or failed
```

- **On worker start,** `recover()` moves everything left in `processing` back to `queue`.
- **Each pickup increments `attempts`** (HINCRBY). If `attempts > 3`, the job killed the worker
  three times (a "poison" job), so it goes to the failed list instead of running again.
- **A crash** (any exception except `HTTPException`) calls `crashed()`: back in the queue if
  under 3 tries, otherwise `give_up()`, which pushes it onto `listright:failed` (the last 100 are kept).
- **A seller's mistake** (bad photo, a 4xx `HTTPException`) fails at once. Retrying won't fix a bad photo.
- **The photo bytes stay in Redis until the job ends,** so a retry still has the photo.
- **To see failures:** `python -m listright.worker --failed`.

**Whiteboard line:** "At-least-once delivery: a job is always in at least one Redis list (pushed
back before it's removed), so a crash can't lose it. Retries are capped, and poison jobs go to a dead-letter list."

**Questions:**
- *At-least-once means a job can run twice?* Yes, if the worker dies after finishing but
  before marking it done. That's safe here because analyzing a photo has no side effects.
- *Several workers?* Each would need its own processing list: `recover()` assumes one worker. It's noted in the code.
- *Backoff?* Not yet: retries are immediate, which is fine for our crashes but not for an overloaded dependency.

---

## 5. Job status as a discriminated union (TypeScript)

**File:** `frontend/src/api.ts`

**Python picture:** like a union of dataclasses that you `match` on:
```python
@dataclass
class Done: status: Literal["done"]; result: object
@dataclass
class Failed: status: Literal["failed"]; error: Error
Job = Queued | Running | Done | Failed

match job:
    case Done(result=r): return r
    case Failed(error=e): raise RuntimeError(e.message)
```
- In TS, `z.discriminatedUnion('status', [...])` checks the server's JSON at runtime.
- The TS type then knows `job.result` exists only when `status === 'done'`. Before, it was optional
  everywhere, so a "done" job with no result slipped through.
- The `default: return job satisfies never` line makes the compiler fail if someone adds a fifth
  status and forgets to handle it here.

**Whiteboard line:** "Invalid states can't be represented: a finished job always carries a result."

---

## 6. Time per step in the logs

**Files:** `listright/pipeline.py` (`timed`), `listright/api.py`, `listright/worker.py`

```python
@contextmanager
def timed(timings, step):
    t0 = time.perf_counter(); yield; timings[step] = round(1000 * (time.perf_counter() - t0))
```
- **API log:** the `analyzed` line now carries `"ms": {"cutout": 1365, "embed": 121, ...}`.
- **Worker log:** each job logs `wait_ms` (time spent queued) and `run_ms`. If wait grows while run
  stays flat, one worker isn't enough.
- **What it found:** the first photo after a start was ~6 s slower (model loading), so the worker
  now loads all three models before taking jobs (`warm_up()`, ~5 s).

**Whiteboard line:** "I can tell you where every second goes, and the logs showed a cold-start cost I then removed."

---

## 7. CI eval regression gate

**Files:** `scripts/ci_eval.py`, `evals/ci/`, `.github/workflows/tests.yml`

- **What runs:** 20 pasted photos (2 per category) with true masks are committed. On every push,
  CI runs the cut-out and the trained picker on them and compares with `evals/ci/baseline.json`
  (16/20 categories right, median IoU 0.913).
- **When it fails:** if it's more than 1 photo or 0.02 IoU worse, the build goes red.
- **The slack exists because** CPU maths differs slightly between machines.
- **Model downloads are cached** between runs, so it takes about 3–4 minutes.
- **After an intended improvement:** `python scripts/ci_eval.py --update` writes a new baseline, which is reviewed in the commit.

**Whiteboard line:** "Unit tests check the code does what I wrote. The eval gate checks it's
still accurate. It would have caught yesterday's cleanup bug automatically."

---

## 8. Presigned uploads to S3-compatible storage (SeaweedFS)

**Files:** `listright/storage.py`, `/uploads` and `/analyze?key=` in `listright/api.py`, `analyze()` in `frontend/src/api.ts`, the `storage` service in `docker-compose.yml`

**Flow:**
1. The page calls `POST /uploads?content_type=image/jpeg&size=<bytes>`. The API answers with a URL like
   `http://localhost:8333/listright-uploads/uploads/5/<random>?X-Amz-Signature=...`.
2. The page PUTs the photo to that URL, straight to storage, with no login header.
3. The page calls `POST /analyze?x&y&key=uploads/5/<random>`. The API checks the key starts with
   `uploads/<your user id>/` and that the stored size is ≤ 15 MB (`head_object`: metadata only, no download).
   Then it queues just the key.
4. The worker downloads the photo, runs the models, and deletes the photo once the job has ended
   (not while a retry is pending).

**Python picture of a presigned URL:**
```python
signature = hmac(secret_key, f"PUT\n{bucket}/{key}\ncontent-type:image/jpeg\nexpires:{t + 300}")
url = f"{endpoint}/{bucket}/{key}?X-Amz-Expires=300&X-Amz-Signature={signature}"
```
- Storage knows the secret and recomputes the signature, so a changed key, content type or
  expiry doesn't match.
- Tested: sending `image/png` to a URL signed for JPEG gets **403**, an unsigned PUT gets **403**,
  and someone else's key gets **404**.
- The browser never sees a key or a secret.

**The gotcha:** the host name is part of the signature. Inside Docker the API reaches storage at
`storage:8333`, but the browser uses `localhost:8333`. So the URL is signed with a client set to
the public address (`S3_PUBLIC_ENDPOINT`). Signing is offline maths, so the API doesn't have to
be able to reach that address.

**Why SeaweedFS and not MinIO:** MinIO's free edition stopped publishing Docker images in late
2025 and was archived in 2026. SeaweedFS is maintained and speaks the same S3 API, and the boto3
code would work on AWS S3 with only a new endpoint and keys.

**Whiteboard line:** "The API hands out permission to upload one file. The bytes go straight to
storage, and the API and queue only ever see a key."

**Questions:**
- *Why not just POST the photo to the API?* That works on a laptop. Behind a load balancer, big
  uploads tie up web workers and memory, and Redis isn't meant to hold megabytes per job.
- *How do you limit the size with a presigned PUT?* The page declares the size, the API refuses
  anything over 15 MB, and the size is signed into the URL (Content-Length): storage refuses any
  other size (tested: 403). The worker also stops reading at 15 MB, because the URL stays valid for
  5 minutes and the file could be replaced after the API checked it (a security review caught that).
- *Abuse?* At most 10 uploads per user at a time, counting stored photos **and** links still valid
  (a Redis sorted set, score = when the link expires). A link counts until it expires even after its
  photo is analyzed, because it could upload again. The slot is reserved first and given back if
  over the cap, so two requests at the same instant can't both slip through. Two automated security
  reviews caught the earlier versions (counting only stored photos; freeing the slot too early).
  Storage also deletes never-analyzed uploads after a day (a lifecycle rule).
