# ListRight design

One page on how ListRight is built and why. Numbers: `docs/results.md`. What breaks: `docs/failure-modes.md`.

## Problem

A seller's listing details (category, color, type) are what eBay buyers filter by. AI listing tools
write free text and guess, so details often aren't one of eBay's standard values, and a messy
background confuses the model. A wrong value hides the item from the buyers filtering for it.

**Goal:** from one phone photo and one tap, fill in details **only from eBay's value list**, say
"not sure" instead of guessing, and write a title and description that claim nothing the seller
didn't confirm. **Constraints:** $0 (no paid APIs, CPU only), every part explainable and measured.

## Architecture

```mermaid
flowchart LR
  P[React page] -- "1. POST /uploads" --> A[FastAPI]
  A -- "presigned PUT URL" --> P
  P -- "2. PUT photo" --> O[(SeaweedFS: S3 API)]
  P -- "3. tap + key (POST /analyze)" --> A
  A -- "202 + job id" --> P
  A -- "enqueue key" --> Q[(Redis queue)]
  Q --> W[Worker]
  O -- photo --> W
  W --> C[SAM 2.1: cut-out] --> K[Photo checks] --> S[SigLIP 2: vector]
  S --> D[Pick details from eBay's list]
  S --> R[(Postgres + pgvector: 6,363 products)]
  W -- result --> Q
  P -- "poll GET /jobs/id" --> A
  P -- "confirmed details (POST /write)" --> A
  A --> WR[Writer: formula title + LLM description + fact check]
  P -- "save" --> A --> DB[(Postgres: users, listings)]
```

The web server never runs a model and never handles the photo: the browser uploads it straight to
storage with a presigned URL (signed for one key, one content type, 5 minutes), the API checks the
key is the user's and the size is under 15 MB from the object's metadata, and queues only the key.
The web server never runs a model. Model work (~1.5–4 s per photo on a laptop CPU) goes through a
Redis queue to one worker per machine, so the API stays responsive and a burst of photos waits in
line instead of exhausting memory.

## Key decisions

| Decision | Why | Evidence |
|---|---|---|
| **Cut the item out before anything else** (SAM 2.1 tiny, one tap) | The background confuses every later step | Category on busy photos: 58.9% raw → 92.5% after the cut-out |
| Pick SAM's **largest** candidate mask, not its top-scored one | SAM's score ranks clean masks, not whole objects; the top one was the chair's backrest | 5/5 test photos; it's also the main failure (takes the neighbour too) |
| Details = **nearest eBay value** in SigLIP 2's vector space, plus a trained linear correction | The answer can only ever be a value on eBay's list | Category 89.2% → 95.7% with the correction |
| **"Not sure"** = a calibrated threshold (≤10% wrong, Clopper-Pearson bound) + a conformal short list | A blank field costs one click; a wrong one hides the item | Color: right 92.1% when it fills in; the short list holds the answer 93.6% of the time |
| Style and Material aren't guessed | Zero-shot Style was right 16% of the time, Material 51.5% | Seller picks them from the list |
| **RAG examples** = 5 nearest catalog products (pgvector HNSW) | Wording like real listings in that category | 97% of neighbours are the same type; HNSW recall@5 0.977 |
| **Title = formula** of confirmed facts; LLM writes only the description | A 0.8B and a 2B LLM both added unverifiable title words | Titles with unconfirmed words: 12/20 (LLM) → 0/20 (formula) |
| Every description sentence is **fact-checked** | The small LLM invents ("Renewed", "BIFMA", "modern") | Sentences with unconfirmed facts are cut; one retry; then a template |
| Qwen3.5-0.8B as the writer | Runs on CPU in ~3 s; the 2B was 40% slower and no better | Writer eval, 20 items |

## Data model (Postgres)

- `products`: the 6,363-product catalog (text fields + a 768-d SigLIP vector, HNSW index).
- `users`: email + bcrypt hash. `refresh_tokens`: hashed, rotating, one family per login.
- `listings`: what ListRight **predicted** next to what the seller **kept**, plus a 480 px thumbnail.
  That pair is the record for the user study: which details sellers accept or change.

## Reliability and security

- **Queue:** the worker moves a job id into a `processing` list (BLMOVE) rather than popping it, so a
  crash mid-job doesn't lose it; crashes get 3 tries, a seller's mistake (bad photo) gets none, and
  after the last try the job goes onto a failed list. Up to 20 jobs wait; more get "busy".
- **Auth:** 15-minute JWT kept in page memory; refresh token in a Secure httpOnly cookie, rotated on
  every use, stored hashed; reusing an old one ends every session of that login. Login attempts are
  rate-limited.
- **Untrusted photos:** size checked from the header before decoding (≤25 MP), one parser for check
  and decode, thumbnails made outside the DB transaction, two at a time.
- **Observability:** one JSON log line per request with ms per step (cut-out, checks, embed, pick,
  search, write) and queue wait vs run time.
- **CI:** pytest (with a real pgvector service), Vitest, type-check, and an **eval regression gate**
  that fails the build if cut-out IoU or category accuracy drops on 20 known photos.

## Evaluation

All evals are scripts that anyone can rerun. Product photos come from Amazon Berkeley Objects
(CC BY 4.0), split by product family so no variant of a test product is in training. Phone photos
have no true outline, so cut-out quality is measured on held-out items pasted onto room photos (an
upper bound). The real test is 50 phone photos, being collected.

## What I'd change at scale

- **More workers:** each needs its own processing list (crash recovery now assumes one worker), and
  retries need a backoff.
- **Uploads:** the same boto3 code runs on AWS S3 with a new endpoint and keys.
- **Catalog size:** at 6,363 vectors Postgres correctly skips the HNSW index (a full scan is faster);
  the index starts to pay off at hundreds of thousands of vectors.
- **Cut-out:** a second "not this part" tap (SAM accepts negative points) for the "took the sofa too" failure.
