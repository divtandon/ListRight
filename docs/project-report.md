# ListRight: project report (29 Dec 2026)

**Live demo:** https://divtandon-listright.hf.space (the sample photo needs no account)  
**Code:** https://github.com/divtandon/ListRight

ListRight turns a phone photo of something you want to sell into an eBay listing. It cuts the item out, checks the photo, finds the eBay category, fills in the details buyers filter by using only eBay's own values, and writes the title and description from details the seller confirmed. When it isn't sure, it says so and offers a short list to pick from, instead of guessing.

## The problem

eBay buyers filter: Color = Black, Type = Floor Lamp. A listing shows up under a filter only if it uses eBay's own value for that detail. Sellers, and the AI tools they use, often write words the filters don't use ("grey", "cream", "wood") or confident guesses that are wrong. In a test on 200 catalog products, a vision AI asked "what color?" gave a color that isn't one of eBay's values 1 time in 5 and was right 39% of the time. A messy photo, with a room behind the item, makes both problems worse.

## What it does, step by step

| Step | How | Model or method |
|---|---|---|
| 1. Cut the item out | Seller taps the item; the largest outline that isn't the whole scene is chosen, refined with a second pass from its box. The seller can pick another outline or tap to add or remove parts. | SAM 2.1 tiny |
| 2. Check the photo | Blurry, too dark or washed out, too small, item tiny in the frame; each with a plain reason. | OpenCV (Laplacian variance at 512 px, brightness, mask area) |
| 3. Find the category | Caption the photo, keep only the item's words ("bathroom scale"), ask eBay; top 3 shown. Any eBay category works. | Florence-2 base + eBay Taxonomy API |
| 4. Fill in details | Compare the cut-out with every value on eBay's list for that category. Fill in only when sure; pre-fill "Check" when likely; otherwise offer 2–3 choices. | SigLIP 2 + trained linear correction, calibrated threshold, conformal prediction sets |
| 5. Write the listing | Title = formula of confirmed details (Color + Material + Type). Description from a small LLM, with the 5 most similar catalog products as wording examples; every sentence is fact-checked. | Qwen3.5-0.8B, pgvector (HNSW), `title_check.py` |

## The hard problem: only eBay's values, and knowing when to say "not sure"

This is selective classification. For category and color:
- A linear correction trained on labelled catalog photos turns SigLIP scores into probabilities.
- **Sure:** fill in only above a threshold chosen so at most 10% of answers are wrong (Clopper-Pearson bound on a calibration split).
- **Likely ("Check"):** pre-filled, at most 25% wrong over sure + likely.
- **Not sure:** a conformal prediction set, a short list that held the right value about 94% of the time.
- The output can only ever be a value from eBay's list.

## Results (measured; dates and methods in [results.md](results.md))

**Headline: cutting the item out first.** 160 held-out products pasted onto busy room photos:

| | Raw photo | Cut-out first |
|---|---|---|
| Category right | 58.9% | **92.5%** |
| Color right when it answers | 52.6% | **89.7%** |

- Cut-out vs true outline: median IoU **0.94**.
- Color with the trained correction: 63.2% → **76.4%** right (904 held-out products, split by product family); fills in on its own for 47.9% of products and is right **92.1%** of those times.
- Category on the same split: 89.2% → **95.7%**.
- Saying "not sure" pays: category accuracy goes 93.0% → 97.2% when it skips 12% of products.
- Category from real phone photos (28 photos): right one first **17/28** using item words, vs 10/28 with whole captions.
- Retrieval: HNSW recall@5 vs exact search **0.977**.
- Writer (20 items): **0/20** titles with unconfirmed words, 0/20 repeated sentences; **10/20** LLM descriptions survive the fact check, the rest fall back to a plain template.
- Values off eBay's list: **0** (by construction).
- Speed on a laptop CPU: about **4.6 s per photo**.

**Real phone photos (small test, 10 home photos):** category right 10/10 on the raw photo, 8/10 with one tap (two sofas cut down to a cushion and called chairs, wrongly "sure"), **10/10** after the seller's fix taps. This is why the extra-tap and outline-picker features exist.

## Issues found through measurement

- SAM's own top score picked only part of the chair in 5/5 test photos; switched to the largest non-scene mask.
- The mask cleanup step dropped the other jars of a set and filled the gaps between stool legs (IoU 0.87 → 0.94 after the fix).
- At 12 MP, sensor noise made a blurry photo look sharper than a sharp one; measuring blur at 512 px fixed it.
- The writer called a chair a "Gaming Desk", added "Renewed" and "BIFMA", called an X-wing model "furniture", and copied "swing arm" from similar products; each became a fact-check rule with a test.
- Sending eBay the whole caption let the scene win (a bathroom scale went to Art Prints); sending only the item's words fixed it.

## Engineering

- **Backend:** FastAPI, SQLAlchemy + Alembic, PostgreSQL + pgvector, Redis job queue with a model worker (202 + job id, page polls).
- **Auth:** bcrypt, 15-minute JWT access token in page memory, rotating hashed refresh token in a Secure httpOnly cookie, reuse ends all sessions, login attempt limits, per-visitor limits.
- **Storage:** presigned uploads to S3 (AWS S3 in production, least-privilege IAM user; SeaweedFS locally).
- **Frontend:** React + TypeScript (strict), zod, TanStack Query.
- **Tests and CI:** 171 pytest tests, 30 Vitest tests, Playwright end-to-end; GitHub Actions runs pytest, an eval regression gate (fails if cut-out IoU or category accuracy drops), lint, Vitest and a strict type-check build.
- **Deploy:** Docker Compose locally; Hugging Face Space (free), Neon Postgres (free), all at $0.
- **eBay:** Taxonomy API with an app token only (`getCategorySuggestions`, `getItemAspectsForCategory`), cached, with a daily lookup budget.

## Limitations

- The trained, measured parts cover 10 home categories (chair, sofa, rug, table, wall art, lamp, planter, jar, stool, pillow); elsewhere details are only "Check" suggestions.
- Most numbers are on catalog photos; the real-photo test is small (10 and 28 photos), enough to find failures, not to give rates.
- Category from the photo is in the top 3 only about 6 times in 10; the seller's words fix most of the rest.
- Color is the weakest detail.
- Items with separate parts (sofas) or thin, see-through ones need extra taps.
- The free CPU host takes a few seconds per step and sleeps when idle.

## Next

- A larger real-photo eval (50 photos) with raw vs cut-out vs a vision-LLM baseline.
- A user study in January: 10–30 sellers list real items; track whether they posted, which details they kept or changed, and whether they came back.

Data: Amazon Berkeley Objects (ABO), CC BY 4.0. All models are free and open (Apache 2.0 / MIT).
