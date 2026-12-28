# ListRight: Plan

*Written 20 Dec 2026. Goal: ready to show by 1 Jan 2027, simple enough to explain every part, and **$0: no paid APIs, no paid hosting**.*

---

## The answer in five lines

1. **Build "ListRight"** (working title). You take a phone photo of something you want to sell. It cuts the item out, flags photo problems, and fills in the eBay listing details using **only eBay's standard values** (the ones buyers filter by).
2. **One-sentence pitch:** "AI listing tools make up details that aren't eBay's standard values, so buyers filtering by color or type never see the item, and messy photos confuse them; mine cuts the item out first, only picks eBay's standard values, and says 'not sure' instead of guessing."
3. **The one hard problem you'll explain:** how do you make the AI pick only from eBay's allowed values, and know when to say "not sure"? Turn the photo and each allowed value into vectors, take the closest one, and leave the field blank if it isn't close enough.
4. **The one number:** detail accuracy on real phone photos, **raw photo vs cut-out first**. This ties your SAM skill directly to the result.
5. **Everything is free:** open models (SAM2, SigLIP, a small open LLM), free eBay APIs, free hosting tiers, and a free labeled dataset.

---

## What I checked

| Source | What I found |
|---|---|
| GitHub: "job application tracker gmail llm" | **55 repos**, one already with evals and prompt-injection tests. Crowded. |
| GitHub: "chat with pdf rag pgvector" | **245 repos.** Very crowded. |
| GitHub: "ebay listing generator ai photo" | **7 repos**, all thin: photo goes to a paid vision API, a description comes back. **None** checks photo quality, cuts out the product, uses eBay's allowed values, or publishes an accuracy number. |
| GitHub: "sam2 product photo … listing" | **0 repos.** |
| GitLab | Search requires sign-in and Explore turned up nothing useful. GitHub is where the competition is. |
| eBay Developer docs | Taxonomy API gives category suggestions and, per category, the allowed details (`getItemAspectsForCategory`). Needs only a free **app token** (no seller login). |
| Free hosting | Hugging Face Space (2 vCPU, **16 GB RAM**, free, sleeps when idle), Neon Postgres (1 GB/project), Upstash Redis (500K commands/month, 256 MB). |
| Test data | **Amazon Berkeley Objects (ABO):** 147K products with photos and labeled color, material and product type. **CC BY 4.0**, free with credit. Ground truth without hand-labeling. |

---

## What the user sees: four steps

1. **Upload a photo and tap the item.** SAM2 cuts it out onto a clean white background.
2. **Photo check.** It flags blurry, too dark, too small, or item tiny in the frame, each with a plain reason.
3. **Listing details.** It picks the category, then color, material and so on, **only from eBay's allowed list**. If it isn't sure, the field stays blank for you.
4. **Title + description (RAG).** It finds the 5 most similar products in a 6,363-product catalog and uses them as wording examples. A small open model writes the title (max 80 characters) and description from **your confirmed details only**. Extra ideas from the similar items appear as suggestions, each showing which product it came from, and you accept or ignore them.

That's the whole product.

**Scope limit:** v1 supports about 10 home and furniture categories (chair, sofa, rug, table, wall art, lamp, planter, jar, stool, pillow) that the ABO dataset covers. Saying "10 categories, done properly" is easy to explain.

---

## The free models (all run on CPU, no API bill)

| Job | Model | Why this one |
|---|---|---|
| Cut out the item | **SAM 2.1 tiny** (Meta, open license) | You already know SAM; the tap picks which object. |
| Pick details from allowed values | **SigLIP 2 base** (Google, Apache; chosen 20 Dec over SigLIP) | It turns a photo and a phrase ("a blue chair") into vectors you can compare. It can only answer with values you give it, so it can't make up details. |
| Find similar products (RAG retrieval) | **SigLIP image embeddings + pgvector** (HNSW index) | Same model as above, so nothing new to install. |
| Write title + description | A **small open LLM**, e.g. Qwen2.5-1.5B-Instruct, run locally, JSON output | Free and private; short, well-defined writing jobs. |

Day 1 includes timing each model on your laptop. If one is too slow on CPU, swap in a smaller one.

**Measured 21 Dec 2026** (laptop CPU, 24 threads, torch 2.16 CPU, `scripts/time_models.py`, median of warm runs):

| Model | Load | Job | Time |
|---|---|---|---|
| SAM 2.1 tiny (31M) | 0.2 s | 1 tap → 3 masks | 0.45 s |
| SigLIP 2 base (375M) | 2.3 s | 1 image embedding | 0.05 s |
| | | 50 allowed-value text embeddings (cacheable) | 0.49 s |
| Qwen2.5-1.5B-Instruct | 2.9 s | title + description, 70 tokens | 4.8 s (14.6 tok/s) |
| Qwen3.5-0.8B | 1.7 s | title + description, 47 tokens | 2.6 s (18.1 tok/s) |
| Qwen3.5-2B | 4.0 s | title + description, 58 tokens | 5.8 s (10.1 tok/s) |

Whole pipeline ≈ 3–7 s per photo; no model needs swapping. First sample outputs: Qwen2.5 wrapped JSON in markdown fences; Qwen3.5-2B added "Vintage", a fact not in the input (exactly what `title_check.py` must catch). Writer choice is decided on 27 Dec with the title-check numbers, not one sample.

---

## RAG: "Similar items"

**R**etrieve, **A**ugment, **G**enerate: look things up first, then write.

1. **Catalog (one-time job):** 6,363 ABO products (every usable one in our 10 categories). SigLIP turns each product photo into a vector (about 30 min on your laptop), stored in pgvector with an **HNSW** index.
2. **Retrieve:** the cut-out photo's vector → the **5 most similar** catalog products.
3. **Augment:** their titles and key features go into the LLM's prompt as reference examples, in a section **separate** from your confirmed details.
4. **Generate:** the LLM writes the title + description as JSON.
   - Facts about *your* item come only from your confirmed details.
   - The similar items only help with wording.
   - Any extra idea from them (e.g. "mid-century style") becomes a **suggestion with its source** (which catalog product it came from). You accept or ignore it.
5. **Bonus:** the 5 neighbors also **vote on the category** (k-NN), double-checking SigLIP's guess.

**How it's measured (automatic, no hand labeling):**
- **Recall@5:** how often at least one of the 5 retrieved products is the same product type (ABO labels are the answer key).
- **Faithfulness:** invented facts in title/description (anything not in your confirmed details). Target: **0**.
- **Exact search vs HNSW:** same results? How much faster?

**Design choices:**
- **Why RAG, not fine-tuning?** Free, the catalog can change without retraining, and it shows its sources.
- **How do you stop it copying facts from similar items?** They come in as a separate input, extra ideas become suggestions you approve, and the checker rejects any unapproved fact.
- **Why HNSW?** At ~6K items, exact search is fine (you measured it). HNSW matters at millions, and you can explain how it works.

---

## Algorithms and concepts used in ListRight

**Image processing (photo checks + cutout)**
- **Laplacian variance:** a 3×3 edge filter; a low score means few sharp edges, so the photo is blurry
- **Brightness from a histogram:** average pixel level + percentage of pure black/white pixels
- **Fill ratio:** item pixels ÷ image pixels
- **SAM2 promptable segmentation:** image encoder + point prompt + mask decoder; it returns 3 masks with confidence scores, you pick the best
- **Mask cleanup:** morphological open/close, largest connected component (BFS / flood fill), hole filling
- **Alpha compositing** onto white with a softened edge
- **Resize/pad keeping aspect ratio;** mapping a screen tap back to real pixel coordinates
- **IoU (intersection over union)** to score a mask against the true outline

**ML / AI**
- **Contrastive image–text embeddings (SigLIP):** photo and text in one vector space
- **Cosine similarity:** normalize the vectors, then take a dot product
- **Zero-shot classification** with prompt templates ("a photo of a blue chair")
- **Top-1 vs top-2 margin as confidence → abstention:** say "not sure" when the best two answers are too close
- **Precision vs coverage trade-off**
- **Small local LLM with deterministic decoding** (temperature 0), JSON output checked against a schema
- **Grounded generation + hallucination check:** extract attribute words, use **set difference** against confirmed details

**RAG**
- **Embedding a catalog** (batch job), vector storage in pgvector
- **k-nearest-neighbor search:** exact scan vs **HNSW** (approximate graph index)
- **k-NN voting** for the category
- **Prompt augmentation** with retrieved examples, kept separate from facts
- **Citations:** each suggestion keeps its source product ID
- **Recall@k** for retrieval quality

**Evaluation and statistics**
- **Golden sets;** validation/test split (tune on one part, report on the other)
- **Accuracy, precision, coverage,** per-field confusion matrix
- **Paired A/B ablation** (raw vs cut-out) + **bootstrap confidence interval**, so 50 photos isn't overclaimed
- **Precision–coverage curve:** sort scores, then prefix sums, O(n log n)
- **Failure-mode analysis;** CI regression gate

**Data structures (good whiteboard material)**
- **Hash map/set:** caching eBay responses, the facts check
- **Queue (FIFO):** Redis push/blocking pop
- **Tree:** eBay's category tree (find the leaf, walk the path)
- **Graph:** HNSW is a layered graph you walk greedily toward the nearest vector
- **Top-k selection** (heap / partial sort)
- **2D arrays + convolution** (the Laplacian); connected components (BFS/DFS or union-find)

**Backend and systems**
- **REST design:** `202 Accepted` for slow jobs, clear error codes, `/health`
- **Producer/consumer jobs:** queued → running → done/failed, retries with exponential backoff, failed-job list, idempotency
- **OAuth 2.0 client-credentials** (eBay app token: no user login, no consent screen)
- **Auth:** bcrypt password hashing, JWT signing (HMAC-SHA256), short-lived access + longer refresh tokens, row-level ownership checks
- **Presigned URLs:** a signed, expiring link lets the browser upload straight to storage
- **Caching with expiry (TTL)** to stay under eBay's API limits
- **Database:** schema design, primary/foreign keys, indexes, migrations (Alembic), ORM (SQLAlchemy), parameterized queries (no SQL injection)
- **Input validation** at the boundary (file type/size); secrets in `.env`

**Frontend and DevOps**
- **TypeScript:** strict mode, discriminated unions + type narrowing, `unknown` + zod runtime validation
- **React:** state/props/effects, TanStack Query caching + polling, form validation
- **Docker:** multi-stage builds, compose networking
- **CI stages:** lint → test → eval; auto-deploy on merge
- **Structured logs, p50/p95 latency, error tracking;** cold starts on free tiers

**Software design**
- **Pure core functions** separated from I/O
- **A fake eBay client for tests** (dependency injection)
- **Unit vs integration vs component tests,** fixtures, fixed random seeds

---

## What we are NOT building

- No paid APIs, no AWS (needs a card), no price prediction, no agents, no model training or fine-tuning.
- No publishing to eBay (stretch only, if you finish early).
- No brand detection in v1. Reading logos needs OCR, so the user types the brand.
- Anything whose reason doesn't fit in one sentence stays out.

---

## Explaining it

**30 seconds:**
"People list things on eBay from a phone photo. AI tools fill in details, but they make up values that aren't eBay's standard ones, so buyers' filters miss the item, and messy backgrounds confuse them. ListRight cuts the item out with SAM2, then picks each detail only from eBay's allowed list by comparing vectors, and leaves it blank when it isn't sure. On real phone photos, cutting the item out first raised accuracy from __% to __%."

**Whiteboard (5 boxes):**

```
Browser (React) ──> API (FastAPI, login) ──> Redis queue ──> Worker
                          │                                   │ 1. SAM2 cutout
                          │                                   │ 2. photo checks
                          └──────── Postgres + pgvector <─────┘ 3. SigLIP vs eBay's allowed values
                                                                4. RAG: 5 similar catalog products
                                                                5. small LLM writes title + description,
                                                                   checker verifies
```

**Common questions:**

- **How does it only pick allowed values?** The photo and every allowed value ("a blue chair", "a red chair", …) become vectors. It picks the closest. It literally has no other options.
- **How does it know when to say "not sure"?** If the best match isn't far enough ahead of the runner-up, the field stays blank. You chose the cutoff from the eval: "at this cutoff it answers 80% of fields and is right 95% of the time" (fill in your real numbers).
- **Why cut the item out first?** A blue chair on a red rug reads as "red". The cutout removes the rug. You measured the difference.
- **Why a queue?** The slow steps take seconds. The page shouldn't wait, and a crashed job gets retried, not lost.
- **How do you know the title doesn't make things up?** A checker compares every color, material and type word in the title against the confirmed details. Any extra one counts as invented. The rate is tracked in the eval.

---

## Who writes what

**Hand-written core (not AI-generated):**
- `photo_checks.py`: blur, brightness, size, how much of the frame the item fills
- `cutout.py`: SAM2 tap → mask → white background
- `pick_details.py`: SigLIP vs allowed values in pgvector, plus the "not sure" cutoff
- `eval.py`: scoring on ABO and your own photos
- `retrieve.py`: top-5 similar catalog products from pgvector + the k-NN category vote
- `title_check.py`: catches invented facts in the title and description

These six files are the depth. You must be able to whiteboard every function in them.

**Generated with help, then reviewed and understood:** the React page, Dockerfiles, CI file, deploy config.

---

## Plan tree

```
ListRight  ($0, ready by 1 Jan)
│
├── 1. Core: you hand-code these (the depth)
│   ├── Sun 21  Setup: eBay dev keys → .env (you sign up), 200 ABO products,
│   │   │       time SAM2 / SigLIP / small LLM on your laptop
│   │   └── photo_checks.py + tests ............ flags a blurry and a dark photo
│   ├── Mon 22  cutout.py (SAM 2.1 tiny) ....... tap → white-background photo
│   ├── Tue 23  eBay Taxonomy → allowed values → Postgres + pgvector
│   ├── Wed 24  pick_details.py (SigLIP + "not sure" cutoff)
│   │   └── night: embed the 6,363 catalog products (RAG, runs by itself)
│   ├── Thu 25  retrieve.py (top-5 similar, HNSW, k-NN vote)
│   │   └── photograph + label 50 items at home
│   └── Fri 26  eval.py ........................ THE NUMBERS
│       ├── ABO: accuracy + how often it answers
│       ├── your 50 photos: raw vs cut-out
│       ├── mask IoU + recall@5
│       └── failure-mode notes
│
├── 2. App around the core
│   ├── Sat 27  FastAPI + auth (bcrypt, access/refresh JWT) + Redis queue + worker
│   │   └── LLM title + description from RAG + title_check.py ... no invented facts
│   └── Sun 28  React + TS (strict, zod, TanStack Query): upload → tap → review → save
│       └── ✂ CUT LINE: if behind → bare page, tests move to Jan
│
├── 3. Ship
│   ├── Mon 29  Docker compose (+ MinIO presigned uploads, /health)
│   │   └── GitHub Actions: pytest + Vitest + 20-item eval
│   └── Tue 30  Auto-deploy: free HF Space + Neon + Upstash (you do every sign-up)
│
├── 4. Show
│   ├── Wed 31  README (diagram + eval table), 90-sec video, demo login
│   └── Thu 1   Buffer → LinkedIn post
│
└── Rules
    ├── Never cut the eval
    ├── Any card / paid-plan prompt → stop, run that piece locally
    └── Claude asks before every action
```

## The hard problem, framed properly: selective classification (added 24 Dec)

"Not sure" is **selective classification**: a model that may abstain. Moving the not-sure threshold only slides along one **risk–coverage curve** (risk = wrong when it answers, coverage = how often it answers): ask less and you're wrong more. The fix is a **better curve**, not a better threshold.

**Target:** when it answers, ≥ 90% right; it asks about at most 1 field in 5.

| Step | What | Research it follows |
|---|---|---|
| 0. Measure | Risk–coverage curve + AURC (area under it, lower = better) for category and color, on a train / calibration / test split of the 6,363-product catalog | Geifman & El-Yaniv 2017; selective-classification benchmark 2024 |
| 1. Better curve | (a) vote from labelled similar products blended with zero-shot (Tip-Adapter); (b) linear classifier on SigLIP vectors, started from the zero-shot text vectors (CLAP, CVPR 2024). Keep only what lowers AURC | Tip-Adapter 2021; CLAP 2024 |
| 2. Target threshold | Per-field threshold picked on the calibration split for ≤ 10% wrong, checked on the test split | Geifman & El-Yaniv 2017 |
| 3. Short guaranteed list | When not sure, show a conformal prediction set ({Black, White, Multicolor}) that contains the right answer 90% of the time, as one-tap chips | Conformal prediction for zero-shot models, CVPR 2025 |
| 4. Real photos | Re-check on the 50 phone photos (catalog → phone is a distribution shift that weakens the guarantee); raw vs cut-out | CLIP color fails with several objects in view (2022): the cut-out should help |

eBay facts that shape it: Color takes **one** value and the list has **Multicolor**, so two-tone items are truly ambiguous (offer Multicolor; keep them out of color accuracy).

## Proving it helps: users and marketplace cost (added 24 Dec)

| For | Number | How | Limit |
|---|---|---|---|
| Sellers | Confident-but-wrong rate, ListRight vs a guess-everything baseline (a vision LLM reading the photo) | 50 phone photos | small sample |
| Sellers | Share of filled fields sellers changed; time to list; came back for a 2nd item | January user study (10–30 people) | self-selected users |
| Marketplace | Cost per listing: small CPU models vs a large paid vision model at published prices | timing script | list prices change |
| Marketplace | Share of filled details that are eBay standard values (findable by filters) | eval | by design 100% for ListRight |
| Marketplace | Fewer wrong details reaching buyers (wrong details drive "not as described" returns) | same as row 1 | **no return data: claim "X% fewer wrong details", never "$Y saved"** |

## Plan: 21 Dec → 1 Jan

| Day | Do | Done when |
|---|---|---|
| Sun 21 | eBay Developers Program sign-up (free), keys in `.env`; download 200 ABO products; time SAM2 / SigLIP / small LLM on your laptop; write `photo_checks.py` + tests | Checks flag a blurry and a dark test photo; model timings written down |
| Mon 22 | `cutout.py` (SAM2.1 tiny) | Tap → clean white-background photo |
| Tue 23 | eBay Taxonomy: allowed values for your ~10 categories → Postgres + pgvector | Can list allowed colors for "chair" |
| Wed 24 | `pick_details.py`: SigLIP vs allowed values + "not sure" cutoff; at night start embedding the 6,363 catalog products | A blue chair → "Blue"; a weird photo → blank |
| Thu 25 | `retrieve.py` (top-5, HNSW, k-NN vote); photograph 50 items at home and write down their color/material | Top-5 for a chair photo are chairs; 50 labeled real photos |
| Fri 26 | `eval.py`: ABO accuracy + coverage; raw vs cut-out; mask IoU; recall@5; failure-mode notes | **The numbers exist** |
| Sat 27 | FastAPI + auth (bcrypt, access/refresh JWT) + Redis queue + worker; LLM title + description with RAG + `title_check.py` | Upload returns instantly; no invented facts; suggestions show their source |
| Sun 28 | React + TypeScript (strict, zod, TanStack Query): upload, tap, review, edit with form validation, save | Full flow works locally |
| Mon 29 | Docker compose (+ MinIO presigned uploads, `/health`) + GitHub Actions (pytest, Vitest, 20-item eval) | Green CI badge |
| Tue 30 | Auto-deploy on merge to a free Hugging Face Space (+ Neon, Upstash); structured logs | Public link works |
| Wed 31 | README (diagram + eval table), 90-second video, demo login | Someone else can try it in 2 minutes |
| Thu 1 | Buffer, then LinkedIn post | n/a |

**Cut line:** if behind on 28 Dec, keep the React page bare and move form-validation polish + component tests to early January. **Never cut the eval or the RAG step.**

**Honest load check:** Sat 27 and Sun 28 are the heaviest days. If they slip, Thu 1 (buffer) absorbs one day; anything beyond that moves to the first week of January.

---

## Cost: $0

| Piece | Free option |
|---|---|
| Models | Open models, run on CPU (laptop or Space) |
| eBay APIs | Free Developers Program |
| Data | ABO (free, CC BY 4.0) + your own photos |
| Hosting | Hugging Face Space free CPU (API + worker in one container) |
| Database | Neon free (Postgres + pgvector) |
| Queue | Upstash Redis free; worker uses blocking pop so idle time barely uses commands |
| File storage | MinIO in Docker (free, S3-compatible) locally; files on the Space's disk for the public demo |
| Errors | Sentry free plan (optional) |
| CI | GitHub Actions (free minutes) |

**Rule:** if any sign-up asks for a card or a paid plan, stop. That piece then runs locally in Docker instead. Everything works on your laptop with `docker compose up` at $0 anyway; the cloud copy is just for a public link.
