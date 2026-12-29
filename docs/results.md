# Measured results

Every number here was measured on the dates shown. The README quotes from this file.

## Category picking (SigLIP 2 base, zero-shot), ABO sample_200, 22 Dec 2026

200 Amazon product photos (clean studio shots), 20 per category. Prompt: "a photo of a {category}".
"Not sure" = top-1 minus top-2 cosine similarity is below the margin.

| Required margin | Answered | Correct when answered |
|---|---|---|
| 0 (always guess) | 200/200 | 93.0% |
| 0.005 | 187/200 | 94.7% |
| 0.01 (current default) | 176/200 | 97.2% |
| 0.02 | 155/200 | 98.1% |
| 0.03 | 132/200 | 98.5% |

Errors at margin 0 are look-alike categories: table→stool (4), pillow→sofa/chair (4), rug→sofa/chair (3), chair→pillow/sofa (3).
Caveat: these are clean catalog photos; real phone photos with messy backgrounds will score lower (that is what the 50-photo eval measures).

## Photo checks, 22 Dec 2026

8 real phone photos of one chair (`data/my_photos/checks`): all 8 classified correctly (4 OK, blurry, too dark ×2, too bright).
Finding: at full 12 MP, sensor noise made the blurry photo score sharper than the sharp one (Laplacian variance 221 vs 190); scoring at 512 px fixed it (837 vs 1885).

## Cut-out (SAM 2.1 tiny), 22 Dec 2026

5 real chair photos, one tap each: the "largest mask" rule picked the whole chair 5/5; SAM's highest-scored mask was only a part 5/5. ~0.8 s per tap on CPU. Details: `docs/guides/cutout.md`.

## Color picking (SigLIP 2 zero-shot, draft 17-color list), ABO sample_200, 22 Dec 2026

161 of 200 products have a clear color label (39 ambiguous/unmapped ABO colors excluded, as decided 21 Dec). Judged inside the true category.

| Required margin | Answered | Correct when answered |
|---|---|---|
| 0 | 161/161 | 52.2% |
| 0.005 | 125/161 | 60.8% |
| 0.01 | 92/161 | 73.9% |
| 0.02 | 52/161 | 82.7% |

Color is much weaker than category. "Not sure" helps a lot (52% → 74% at margin 0.01) but costs coverage. Idea to test: pick color from the cut-out's actual pixels (masked dominant color) instead of text prompts.
Caveat: the color list is a from-memory draft until eBay's real list is fetched.

## End-to-end pipeline on real chair photos, 22 Dec 2026

`python -m listright.pipeline PHOTO X Y` (cut-out → checks → category → color → 5 similar catalog products → title → title_check).

- Retrieval: for the gaming chair, all 5 nearest catalog products were gaming/racing office chairs (cosine 0.83–0.85).
- Color: "not sure" on all 4 photos (black-and-white chair, margin < 0.01). Arguably correct: it is two colors.
- title_check caught, during development: colors copied from neighbors ("White", "Gray"), brands ("AmazonBasics", "Umi"), "Renewed", "BIFMA", and the 0.8B model calling the chair a "Gaming Desk".
- Fixes that worked: fact words are removed from the example titles before the model sees them; the prompt requires the item noun in the title.

Writer comparison (same 4 photos, after fixes; seconds = whole pipeline incl. model loading):

| Model | Passed check | Time | Sample title |
|---|---|---|---|
| Qwen3.5-0.8B | 4/4 | 13–14 s | Ergonomic Chair with Removable Headrest and Cushion |
| Qwen2.5-1.5B | 4/4 (before "BIFMA" was added as a claim word) | 14–15 s | BIFMA Gaming/Racing Style Office Chair |
| Qwen3.5-2B | 4/4 | 16–18 s | Ergonomic Gaming Chair with Removable Headrest |

**Known limit:** feature words copied from similar products ("removable headrest", "swivel") are not checked. They are usually true for look-alike items but are not confirmed by the seller.

## Experiment: color from pixels instead of SigLIP (rejected), 22 Dec 2026

k-means (k=3) in Lab color space on item pixels, nearest of 14 reference colors, share-weighted vote. Same 161 ABO products.
Result: **20.5%** correct (SigLIP text prompts: 52.2%). Shading and shine pull real colors toward Gray/Silver (13 Multicolor→Silver, 7 Black→Silver, 6 Brown→Gray).
Decision: keep SigLIP for color. Pixel color doesn't know what "the color of a sofa" means; SigLIP learned it from captions.

## Stage timings, models loaded (second run), good.jpg, 22 Dec 2026

| Stage | Time |
|---|---|
| cut-out (SAM 2.1 tiny, 12 MP) | 1.13 s |
| photo checks | 0.01 s |
| details (SigLIP category + color) | 0.34 s |
| retrieve top-5 of 6,363 (NumPy exact) | < 0.01 s |
| write + title_check (Qwen3.5-0.8B) | 4.73 s |
| **total** | **6.22 s** |

Catalog build: 6,363 images embedded in 292 s (~22 images/s).

## Retrieval in Postgres: pgvector HNSW vs exact NumPy, 22 Dec 2026

`scripts/load_catalog_db.py`: 6,363 products loaded into Postgres 17 + pgvector 1.0 (Docker, localhost) in 5.4 s.
HNSW index: cosine, m=16, ef_construction=64 (pgvector defaults). 200 random catalog products as queries, seed 42.

| Search | recall@5 (vs exact) | time per query |
|---|---|---|
| exact NumPy (vectors in memory) | 100% (reference) | 0.9 ms |
| pgvector HNSW (SQL over localhost) | **98.1%** | 14.5 ms |

At 6,363 products exact search is faster: the HNSW time is mostly the round trip to Postgres and sending 768 numbers as text.
Why keep pgvector anyway: the catalog lives in one database that the API, the worker and the hosted demo all share, instead of a 20 MB file loaded into every process. HNSW only pays off on speed at much larger catalogs (not measured here).

## Real eBay values replace the draft, 23 Dec 2026

`scripts/fetch_ebay_aspects.py` against the live Taxonomy API (EBAY_US). Categories: eBay's top suggestion for 9 of 10; PLANTER pinned to 260926 "Planters & Vases" (top suggestion was garden "Baskets, Pots, Window Boxes & Saucers"; ABO planters are decor).

- **Color list:** 16 values, same in all 10 categories. The draft (written from memory) had the same 16 plus Bronze.
- **Ivory/Cream → Beige** confirmed: eBay has Beige and no Ivory or Cream.
- **Mode:** Color, Type and Style are `FREE_TEXT` (eBay recommends the list but accepts other text); a few aspects are `SELECTION_ONLY`. So the pitch now says "eBay's standard values (the ones buyers filter by)", not "values eBay accepts".
- **New aspects the pipeline now predicts:** Type (1–35 values per category, e.g. CHAIR: Accent, Dining, Floor, Folding, Hanging, Office Chair), Style (21–83), Material (13–105; chairs use "Frame Material" / "Upholstery Fabric" instead, not predicted yet).

Re-run on the same 200 ABO photos with the real list: **identical numbers** (category 93.0% → 97.2% at margin 0.01; color 52.2% → 73.9%). Bronze was never the right answer for these products. Type, Material and Style have no ground-truth labels yet, so they are not measured.

## Writer with seller-confirmed facts, 23 Dec 2026

Problem seen on the page (22 Dec): the description said "adjustable height and tilt" and "durable materials" for a plain photo. Fixes: eBay's own Features values became blocked feature words (adjustable, swivel, tilt, durable, ergonomic...); the fact vocabulary is now per category without eBay's 4,563-name Brand list (it contains plain words like "Durable", "Tilt"; with it every description failed: 15,940 terms → 2,185); invented description *sentences* are cut instead of discarding the whole text.

Qwen3.5-0.8B, gaming chair, 3 similar products as examples:

| Confirmed by the seller | Title | Description kept | Cut |
|---|---|---|---|
| Category only (all details "not sure") | Chair with Gaming Racing Style Headrest | word salad, nothing invented | — |
| Type Office Chair, Color Black | Office Chair - Black | 2 sentences | high quality, durable |
| + Style Mid-Century Modern | Mid-Century Modern Black Office Chair | 1 sentence | classic black |
| Color White only | White Chair (template) | template | chair with headrest (twice) |

Takeaway: with no confirmed details the writer has nothing true to say; the page must ask the seller first (`POST /write` after confirming), not write on upload.

## Cut-out: second SAM pass with a box + smoothed edge, 23 Dec 2026

Problem seen on the web page: on a front-facing photo of a black chair on a dark floor (tap on the seat), the tap-only mask kept wall patches, had ~16 px staircase edges (SAM predicts on a 256x256 grid, upscaled to 4032 px), and lost the base and wheels.

Fix: run SAM's mask decoder a second time with the tap **plus the first mask's bounding box** (reuses the image encoding), and blur SAM's raw scores by about one grid cell before the >0 cut. Judged by eye on 4 real chair photos × before/after (no ground-truth masks yet; measured properly with the 50 eval photos):

| Photo | Before (share of photo) | After | What changed |
|---|---|---|---|
| IMG_7512, tap on seat | 23.8% | 28.0% | base, wheels and both armrests now in; wall blobs gone |
| IMG_7512, tap on backrest | 24.0% | 28.0% | same |
| IMG_7506 | 26.7% | 27.1% | smoother edge, armrest whole |
| IMG_7509 | 23.9% | 24.2% | smoother edge, stray bits gone |

Cost: about +0.1 s per photo (decoder only). Tried and **rejected**: dropping candidates SAM scores below 0.1. On IMG_7512 it kept only the seat cushion (9.1%). Still wrong: a small patch of wall between the right armrest and the seat stays in.

Side effect on the page: with the cleaner cut-out, SigLIP picked Type = Office Chair confidently (before: not sure, Floor vs Office).

## "Not sure", done properly: risk-coverage, a trained correction, conformal sets, 24 Dec 2026

Framing: selective classification (Geifman & El-Yaniv 2017). Moving the not-sure threshold only slides along one risk-coverage curve; a better model or confidence moves the curve. AURC = area under it (lower = better). Code: `listright/selective.py` (tested), `scripts/selective_experiment.py`.

Data: the 6,363-product ABO catalog (SigLIP 2 vectors already computed), split 60/20/20 into train (labelled examples) / calibration (temperature, settings, thresholds, conformal cut-off) / test (every number below). **Split by product family** (brand + first name words, plus shared photos), so no size/color variant of a test product is in training. A split by photo only gave slightly better numbers (color 79.9% overall), which shows some variant leakage, so the family split is the one reported. Color = products whose ABO color maps to exactly one of eBay's 16 colors (two-tone/unmapped left out).

Methods: **zero-shot** (today); **+vote** (Tip-Adapter: zero-shot + similarity-weighted vote of labelled training photos); **+probe** (zero-shot + a linear correction trained on SigLIP vectors, L2-kept near zero-shot, CLAP-style); **+probe+vote**. Settings picked by calibration log-loss.

Category (test 1,269):

| Method | Right overall | AURC | Step 2: answers (guaranteed ≤10% wrong) | right when answering |
|---|---|---|---|---|
| zero-shot | 89.2% | 0.021 | 89.8% | 94.2% |
| +vote | 92.8% | 0.014 | 99.9% | 92.8% |
| **+probe** | **95.7%** | **0.005** | **98.9%** | **96.5%** |
| +probe+vote | 95.4% | 0.006 | 99.1% | 96.2% |

Color (test 904):

| Method | Right overall | AURC | Answers at 90% right (best case on test) | Step 2: answers (guaranteed) | right | Step 3: set holds truth | one value | ≤3 values |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 63.2% | 0.203 | 13.3% | 0.0% | n/a | 91.9% | 11.3% | 55.1% |
| +vote | 65.5% | 0.187 | 3.4% | 17.8% | 87.0% | 91.5% | 11.3% | 61.1% |
| **+probe** | **76.4%** | **0.097** | **60.3%** | **47.9%** | **92.1%** | **93.6%** | **42.6%** | **92.8%** |
| +probe+vote | 77.8% | 0.111 | 56.7% | 21.2% | 90.6% | 93.1% | 40.5% | 91.5% |

Step 2 = threshold on top probability chosen on calibration so the Clopper-Pearson upper bound on error is ≤10% (δ = 0.1). Step 3 = split-conformal sets (score 1 − p(true), α = 0.1): instead of a bare "not sure", the seller picks from a short list that held the right color 94% of the time. These are the settings saved to `models/pickers.npz` (84 KB) that the app uses.

Reading: the trained correction halves AURC for color and cuts it 4× for category; the vote adds nothing on top of it and is dropped. The temperature-scaled probability ranks errors better than today's top-1 minus top-2 cosine margin (color AURC 0.097 vs 0.154 with the same probe). **Not yet shown:** that this holds on phone photos. The probe learned from clean catalog shots; the 50 real photos (raw vs cut-out) are the check, and the cut-out makes a phone photo look more like a catalog shot.

The app now uses these settings for category and color (`listright/pick_details.py: choose_trained`; Type/Material/Style keep the margin rule). `listright/eval.py` reports a "trained" row next to the margins. **Do not quote its numbers on `labels_sample_200.csv`** (category 99.0%, color 95.0% on 60/161 answered): those 200 products are part of the catalog the correction was trained on. The held-out numbers above, and the 50 phone photos (never seen in training), are the honest ones.

## Style is no longer guessed, 24 Dec 2026

Zero-shot Style on the 1,373 catalog products whose ABO style matches an eBay Style value (plus Modern/Contemporary → "Contemporary/Modern", Mid-Century → "Mid-Century Modern"): **16.0% right** when always guessing; with the margin rule it answered 14.1% and was right 21.1% of those. Per category it ranged from 0% (rug, wall art when answering) to 51% (sofa when answering), over 31–83 possible styles. ABO's style labels are weak too: 1,276 of them are just Transitional / Modern / Contemporary, and Transitional is not an eBay value. So Style is now a plain optional dropdown of eBay's values: no prediction, no "not sure" question. That is one less question per listing instead of a random "Empire" for a gaming chair.

## Material is no longer guessed either, 24 Dec 2026

Zero-shot Material (margin rule) on the 1,454 catalog products whose ABO material matches an eBay Material value: answered 25.7%, **right 51.5% when it answered**. By category, right when answering: jar 92.3% (117 answered; 88% of jars are "Plastic"), rug 87.5% (8), planter 83.3% (12), wall art 51.1%, pillow 50.0%, table 16.8%, lamp 5.4%. Chair, sofa and stool have no Material list on eBay (they use Frame Material / Upholstery). Same rule as Style: a detail is guessed only if it is measured at ≥ 90% right when it answers, so Material is now an optional dropdown. Next option: a trained correction for Material like Color's (eBay lists differ per category, 13–105 values).

**Type is still guessed and still unmeasured** (ABO has no Type labels). The 50 phone photos should record Type too, so it can be measured.

## Head-to-head on 200 held-out products (catalog photos), 24 Dec 2026

`scripts/make_heldout_labels.py`: 20 products per category from the product-family test split, so the trained picker never saw them; 142 have a color that maps to one eBay color. ListRight (`python -m listright.eval data/abo/labels_heldout_200.csv`, trained row): **category** fills in 199/200, **98.0%** right; **color** fills in 51/142 (36%), **88.2%** right (slightly under the 90% target; ± about 9 points at n = 51).

Baseline on the same 200 products (`scripts/vlm_baseline.py`, Qwen3.5-2B reading the photo at 768 px, greedy, always answers):

| Same 200 held-out catalog products | Category right | Color right | Color wrong among the colors it filled in | Color not an eBay value | Seconds / photo |
|---|---|---|---|---|---|
| Vision LLM, free prompt ("what color?") | 88.0% | 38.7% | 61.3% | 20.5% (41/200) | 4.7 |
| Vision LLM, told eBay's 16 colors | 90.0% | 50.7% | 49.3% | 0% | 4.3 |
| ListRight, forced to always answer | n/a | 69.7% | 30.3% | 0% | n/a |
| **ListRight as shipped** | **98.0%** (fills 199/200) | **88.2%** of the 51 it fills in | **11.8%** (6/51) | **0%** | n/a |

When ListRight doesn't fill color in (91 products), its short list (2.7 values on average) held the right color 91.2% of the time. Free-prompt colors that aren't eBay values: wood ×8, cream ×5, tan ×3, black and white ×3, light gray, grey (eBay spells it Gray), blue and white, mint, copper, olive, multi, plaid. Catalog photos, not phone photos; one small baseline model. A bigger vision model would likely do better, and the 50 phone photos are still the real test.

## Retrieval: is the HNSW index worth it? 25 Dec 2026

`python -m scripts.retrieval_eval`: 200 catalog products as queries (seed 42), each with itself left out, k = 5.

| | Result |
|---|---|
| HNSW recall@5 vs exact search | **0.977** (all 5 found for 94.5% of queries) |
| Neighbours of the same product type (no category filter) | **97.0%** |
| NumPy exact, in memory | 1.1 ms median |
| Postgres exact (full scan) | 13.4 ms median |
| Postgres HNSW (index forced) | 2.2 ms median, 10.0 ms p95 |

Finding: left alone, Postgres's planner **does not use the HNSW index** at 6,363 vectors; it reads every row, and the query plan shows why (a full scan is cheaper than walking the graph at this size). The index only matters at hundreds of thousands of vectors. So the eval forces the index to measure its real recall. At this catalog size, plain NumPy in memory is fastest; Postgres is there so a deployed server needs no catalog files and can grow.

## Writer: why it fell back, and what fixed it, 24–25 Dec 2026

`python -m scripts.writer_eval`: 2 catalog products per category (20, seed 42). Confirmed facts = category + the product's own color and material when they are exact eBay values; 5 similar products (itself left out) as examples. Qwen3.5-0.8B on CPU.

Cause found on 24 Dec: example titles were cut into fragments ("/ Style - with Headrest and - ( )"); the model copied "with Headrest" and the fact check rejected it on both tries, so every listing got the template title. Fixes: drop everything after "with" in examples (parts and features), leftover punctuation, units and the "x" of "18 x 18"; treat words the catalog only ever writes capitalized (997 product-line names like Decatur, Goodwin, Carson) as facts; a title may not name another object ("Office Chair Essentials Desk"); fact-check terms under 3 letters are ignored ("A++" had become "a" and cut every sentence with the article "a").

| | Before (24 Dec) | After (25 Dec) |
|---|---|---|
| LLM's own title kept (else safe template) | 0 of the live chair tries | **15/20** |
| Titles with words that aren't confirmed facts | n/a | 12/20 |
| Descriptions with repeated sentences | yes (chair) | **0/20** |
| Time per item | | 4.6 s |

Honest limits: the fact check only knows listed fact words (eBay values, catalog colors/materials/brands, claim words, names). Descriptive words it can't verify still get through: "Planter with soil and drainage holes", "Woven Tufted Stool Seating", "Luxurious Soft Pillow". "Essentials" isn't caught (it's also a plain English word). Common words that are also eBay values ("space", "design", "classic") cut harmless description sentences. Next: compare a larger writer model on the same 20 items (27 Dec decision).

## Writer decision: a bigger model, or a formula title? 25 Dec 2026

Same 20 items, same fact check. Run per model: `LISTRIGHT_WRITER=<model> python -m scripts.writer_eval` (one CSV per model in `data/eval/`).

| | Qwen3.5-0.8B, LLM title | Qwen3.5-2B, LLM title | **Qwen3.5-0.8B, formula title + LLM description** |
|---|---|---|---|
| LLM text kept (title before / description now) | 15/20 | 12/20 | 13/20 |
| Titles with words that aren't confirmed facts | 12/20 | 10/20 | **0/20** (by construction) |
| Repeated description sentences | 0/20 | 0/20 | 0/20 |
| Time per item (CPU) | 4.6 s | 6.5 s | **3.2 s** |

The 2B model is 40% slower and still invents title words ("Wall Art on Wooden Door", "Planter Wall Hanging Oval", "with Switch for Each Socket"), so a bigger model doesn't fix it. **Decision: the title is a formula of confirmed facts (Color + Material + Type, the order eBay recommends); the LLM writes only the description, using the 5 similar products as wording examples, and every sentence is fact-checked.** Writer stays Qwen3.5-0.8B.

Honest limits of the descriptions: in 7/20 no sentence survived two tries, so the seller gets the template ("Sofa. See photos for details."); sofas, stools and tables fail most because the model keeps adding "modern", "plush", "counter height". Sentences that do survive can still state features the check can't verify, because it only knows listed fact words: "with a low back", "featuring a lid", "handtufted", and once "ready to ship" (a shipping claim). The seller sees the description before saving and can edit it.

Re-run 27 Dec 2026, after size and weight words (compact, lightweight, small, large…) became fact words and repeated sentences are kept once (the live writer had called a full-size chair "compact and lightweight… fits well in small rooms" three times): **unchanged, 13/20 descriptions kept, 0/20 extra title words, 0/20 repeats**; 4.1 s/item on this run. Size words were cut in 1 item (a lamp) whose description survived on other sentences.

## Cut-out quality and raw vs cut-out, on pasted photos, 25 Dec 2026

Real phone photos have no true outline to score against, so: `scripts/make_pasted_photos.py` pastes each of the 200 held-out products (never seen by the trained picker) onto another product's in-room photo. The catalog photo is the item on white, so its exact outline is known; real gaps (between legs, inside a frame) stay open. 160 usable (36 skipped: not on white, or a white item lost against white; 4 products share a photo with another, counted once). Tap = the point deepest inside the item. **These are easier than real photos** (no shadows, lighting doesn't have to match, crisp edges), so treat every number here as an upper bound until the phone photos are in.

**Mask IoU** (`scripts/mask_eval.py`; IoU = overlap / union with the true mask):

| | tap only (SAM pass 1) | + box pass | + cleanup, first version | **+ cleanup, fixed** |
|---|---|---|---|---|
| Median IoU, 160 photos | 0.952 | 0.944 | 0.866 | **0.940** |
| Photos with IoU ≥ 0.8 | 78% | 76% | 58% | **76%** |
| Jars (sets of 2–4) | 0.893 | 0.887 | 0.543 | 0.885 |
| Stools | 0.946 | 0.929 | 0.679 | 0.925 |
| Tables | 0.908 | 0.918 | 0.732 | 0.918 |

Finding: the cleanup step was **making cut-outs worse**. It kept only the biggest blob (dropping the other jars of a set) and filled every hole (filling the space between stool and table legs with background). Fixed: keep every blob at least 5% the size of the biggest, fill only holes under 2% of the item (glare). The real chair photo (IMG_7512) is unchanged (27.1% of the photo, base and wheels kept). The box pass is neutral here; it was added for a real photo where the tap-only mask dropped the base, so it stays until the phone photos say otherwise. SAM time 0.55 s per photo (both passes, 768 px). Where the remaining 24% go wrong: `docs/failure-modes.md`.

A bug in the test set, found while reading the worst cases: two held-out products share one photo, so the second overwrote the first's pasted photo and mask while both rows stayed, giving two IoU = 0 rows. The generator now skips repeats; the numbers above are after the fix (the CI set had no repeats).

**Raw photo vs cut-out** (`python -m listright.eval data/eval/pasted/labels.csv`, trained picker = what the app uses):

| | Raw photo | **Cut-out** |
|---|---|---|
| Category: answered / accuracy | 158/160, 58.9% | 159/160, **92.5%** |
| Color: answered / accuracy | 19/115, 52.6% | 29/115, **89.7%** |

On clean catalog photos category accuracy is 95.7% (24 Dec), so a busy background costs 37 points and the cut-out wins back 34 of them. Color still says "not sure" for most items (it answers 29 of 115), which is the intended trade: when it answers, it's right 9 times in 10.

## Three levels: sure, likely ("Check"), not sure, 27 Dec 2026

Why: on a real phone photo of a gaming chair the page asked for Type and Color and filled only Category, so the seller did most of the work. A second, looser calibrated cut-off now pre-fills a **likely** value with a "Check" stamp; the seller changes it only if it's wrong. Same method as above (`scripts/selective_experiment.py data/abo family`, product-family split, Clopper-Pearson, δ = 0.1): *sure* = at most 10% wrong, *likely* = at most 25% wrong over sure + likely together. The earlier settings came out identical on rerun; only new keys were added to `models/pickers.npz`.

| Held-out test | Sure: filled in | Likely: pre-filled, "Check" | Not sure: asks |
|---|---|---|---|
| Category (1,269) | 98.9%, 96.5% right | 0% | 1.1% |
| Color (904) | 47.9%, 92.1% right | 47.6%, **64.9% right** | 4.5% |

So color is now pre-filled 96% of the time, about 78% right overall; the Check stamp is what keeps that honest.

**Type, measured for the first time.** ABO has no Type field, so labels come from product names: a name containing exactly one eBay Type value ("... Office Chair, Black") gets it (3,164 products; categories with one Type are skipped). These labels lean easy and lopsided. Findings:

- The old rule (zero-shot, margin ≥ 0.01) filled Type in **43.6%** of the time and was right only **48.8%** of those. Zero-shot is 28.6% right overall. The page was confidently wrong about half the time.
- A trained correction per category (same as color's), against always answering the most common type:

| Type, test | Trained | Always the most common |
|---|---|---|
| Table (86) | **91.9%** | 54.7% Coffee Table |
| Lamp (78) | **85.9%** | 57.7% Table Lamp |
| Chair (94) | **80.9%** | 68.1% Accent Chair |
| Pillow (49) | 100% | 85.7% |
| Sofa (118) / Wall art (84) / Planter (34) | 90.7 / 98.8 / 100% | 89.8 / 95.2 / 97.1% (no real gain) |

For chairs the "sure" cut-off missed its target on test (19% wrong, not ≤ 10%; 126 calibration items). **Decision:** Type is never "sure": at best "likely", pre-filled with a Check stamp. Stools and jars (too few or one-sided labels) use the zero-shot margin with a calibrated likely cut-off (0.023). On the two gaming-chair phone photos Type is now pre-filled as Office Chair (right) instead of "not sure" or Accent Chair.

**Multicolor pixel rule: not shipped.** Two big, far-apart colour clusters (k-means, Lab) in the item's pixels, tuned on half of 1,199 catalog photos to flag ≤ 5% of single-colour products, caught only **10.6%** of two-tone products on the other half and flagged **6.0%** of single-colour ones. Catalog photos are shot on white, so white parts vanish (a black-and-white chair reads as black), and "Multi" rugs have many colours, not two. Instead, when Color is not sure, "Multicolor" is always one of the buttons.

Still to do: all of this is on catalog photos; the 50 phone photos are the real test, and should record Type.

## "Not one of my items" check (28 Dec), and why it no longer warns

Before picking details, ListRight compares the cut-out with all 6,363 catalog products. At first, if even
the closest was below a cosine similarity of **0.65**, the photo got a problem ("This doesn't look like
one of the home items ListRight covers…"). Script: `scripts/scope_eval.py` (the seller photos stay
private, so the CSV is not in the repo).

| Set | Photos | Closest-match similarity (min / median) | Passes at 0.65 |
|---|---|---|---|
| Pasted held-out catalog items (own entry left out) | 160 | 0.651 / 0.885 | 160 / 160 |
| Seller's own photos of home items | 10 | 0.673 / 0.784 | 10 / 10 |
| Seller's photos labelled "not a home item" | 19 | 0.540 / 0.647 | 8 / 19 (11 caught) |

**Correction:** 3 of the 19 "not a home item" photos are a Star Wars X-wing **lamp**: a real home item,
labelled wrong. The check called it "not a home item", which is exactly the failure a seller hits. So the
warning was removed: a low score now only stops ListRight from putting its own 10-category guess first,
and the category comes from the photo's caption and eBay instead (next section).

## Any eBay category: caption the photo, ask eBay (28 Dec)

Picking among only 10 categories fails for everything else a seller owns. Three ways to get an eBay
category from a real photo, on 28 of the seller's photos (labels kept private; script `scripts/category_eval.py`):

| Method | Right first | Right in top 3 |
|---|---|---|
| A. SigLIP 2: cut-out vs the names of all 15,111 eBay leaf categories | 4 / 28 | 5 / 28 |
| B. Florence-2 caption of the cut-out → eBay `getCategorySuggestions` | 9 / 28 | 12 / 28 |
| C. Florence-2 caption of the whole photo → eBay `getCategorySuggestions` | 10 / 28 | 15 / 28 |
| B and C together (top 3 of both, counted by hand) | | about 17 / 28 |

ListRight uses B and C together. The caption is shown in a box the seller can change; changing the words
asks eBay again. The X-wing is captioned "a model of a fighter jet on a stand" (eBay: Desk & Shelf Models);
typing "x-wing lamp" makes Lamps the first choice, with that category's 52 details.

Honest limits: 28 photos is small, and B is held back by the cut-out failing on about 7 of them. Even at
best, the right category is in the top 3 about 6 times in 10, so the seller's words matter: the page asks
"What is it?" first, and says that is why. Details for categories outside our 10 come straight from eBay's
own value lists; Color and Type are guessed only when eBay's list has at most 300 values, and they are
never marked "sure" there (no calibration data outside our 10).

## Cut-out on real photos: let the seller pick the outline (28 Dec)

On 28 of the seller's phone photos (taps estimated by hand), the cut-out was wrong 10 times:
4 because the estimated tap missed the item (a real seller taps the item; the page offers "tap a
different spot"), 3 because SAM's right outline was there but the "largest that isn't the whole
scene" rule picked one that spilled onto the wall or floor (an LED floor-lamp rod, a TV, a glass
bathroom scale), and 3 thin or see-through items where none of SAM's 3 outlines was right (a bike
frame, a model on a thin pole, a TV reflection).

A better rule was tried first: SAM's stability score (does the mask hold when the cut-off moves).
It doesn't separate them: the spilled lamp and scale masks scored 0.20, the correct whole gaming
chair 0.14 and whole sofa 0.28. From one tap SAM can't tell "the chair" from "the chair and the wall",
so the page now shows SAM's other outlines as small previews and the seller picks one; it fixes the 3
spilled photos. Each option gets the same second (box) pass as the default, so its preview is exactly
what picking it cuts out (SAM on a 12 MP photo: about 1.5 s with the options). The default pick is
unchanged, so the pasted-photo numbers above still hold. Not fixed: the 3 thin or see-through items;
"tap the background to remove it" (negative taps) is the next step for those.

## Ask eBay with the item's words, not the whole caption (28 Dec)

eBay's category suggestions are a keyword search. "A bathroom scale sitting on a tiled floor next to a
shower." gave Art Prints, Shower Curtains, Art Photographs: the scene words won. "bathroom scale" gave
Scales and Bathroom Scales. `describe.item_words` keeps the caption up to where it starts describing the
scene ("sitting", "on", "with", "next to"…). Same 28 photos, one run (the script now turns photos
upright as the app does, so the full-caption numbers differ by one from the table above):

| Sent to eBay | Right first | Right in top 3 |
|---|---|---|
| Whole-photo caption, full sentence (before) | 10 / 28 | 14 / 28 |
| Both captions, full sentences (the app before) | 10 / 28 | 14 / 28 |
| **Both captions, item words only (the app now)** | **17 / 28** | **17 / 28** |

5 photos gained (saucer chair, bar stools, laptop, bike, bathroom scale) and 2 lost: the caption's
subject was something else in the photo ("a robot … in front of a tv" became "robot"; "small laundry
room with a washer…" became "small laundry room"). Mixing in one full-sentence answer scored 18, but
that rule was tuned on these same 28 photos, so it was not taken.

## Writer outside our 10 categories: the seller's words name the item (28 Dec)

Live, an X-wing lamp listed in eBay's "Desk & Shelf Models" got the title "Desk & Shelf Models" and
the description "It is a versatile piece of furniture…". The only confirmed fact was the category name;
the model read "Desk & Shelf" as furniture, and the fact check took "desk" and "shelf" from the same
name as what the item is. Now the "What is it?" words (the seller's own) replace the category name
for categories outside our 10, they are the title's noun, and "furniture" is an object word.
Same X-wing, real model: no seller words → "furniture" cut, template description; "model of a fighter
jet" → title "Model of a Fighter Jet", "This is a model of a fighter jet. The item is a miniature
replica of a real fighter jet."; "x-wing lamp" → title "X-Wing Lamp", template description ("classic"
was cut twice). Our 10 keep the formula title; the 20-item writer eval is unchanged: 13/20 descriptions
kept, 0/20 extra title words, 0/20 repeats (4.6 s/item).

Near-repeats (28 Dec): live, "This is a model of a fighter jet. The item is a model of a fighter jet."
kept both sentences, because the repeat check compared exact words. A sentence is now dropped when it adds
no content word (words other than fillers like "this", "the item", "is", "a") that an earlier kept
sentence didn't already say. Writer eval re-run: unchanged, 13/20 kept, 0/20 extra title words, 0/20 repeats.

Copied phrases (28 Dec): the live sample lamp's description read "with a cut-out design and a swing arm".
The lamp has neither; both came from the names of two similar catalog products ("Cut-Out Living Room Standing
Floor Lamp", "Swing-Arm Floor Lamp"). They passed the fact check because they are not eBay values or claim
words. Now any two-word phrase from a similar product's name that the confirmed details don't contain cuts the
sentence ("floor lamp" stays when Type is Floor Lamp). Writer eval re-run: **13/20 → 10/20 descriptions kept**,
0/20 extra title words, 0/20 repeats, 4.1 s/item. The three that now use the plain template had copied
"high back", "counter height", "woven tufted" (stools), "runner rug", "wooden door" and "old city" (wall art):
details nobody confirmed. Fewer descriptions, but none of them claim parts the item may not have.

## Real phone photos: raw vs cut-out, and the seller's fix taps (28 Dec)

`python -m listright.eval data/my_photos/eval/labels.csv` on 10 of the seller's own photos of home items
(5 chairs, 2 lamps, 2 sofas, 1 stool; labels and photos private). Labels by the developer, from the photos;
color only where it is clear (5 photos: gray saucer chair, black mesh chair, black LED rod lamp, 2 black
sofas). Taps on the item (the earlier category-eval taps missed 2 chairs). The eval now reads photos
upright, as the app does.

| | Raw photo | Cut-out, one tap | Cut-out after the seller's fix taps |
|---|---|---|---|
| Category right, trained picker ("sure") | 10/10 | 8/10 | 10/10 |
| Color pre-filled (sure or Check) / right | 5 / 3 | 3 / 2 | 5 / 5 |
| Wrong "sure" answers | 0 | 2 | 0 |

The cut-out's pasted-photo gain (58.9% → 92.5%) did not show here: these photos have one big item in the
middle, so the raw photo is already easy for category. The 2 cut-out misses are the sofas: one tap cut out
only the seat cushions (no single SAM outline had the whole sofa), and a cushion on white looks like a chair,
so the picker was wrongly sure: the selective-prediction guarantee assumes the cut-out shows the whole item.
The fix is the seller's extra taps (SAM takes several points, "part of it" / "not part of it"): 4–5 taps on
the other cushions cut out the whole sofa (SOFA), and one tap on the wall behind the LED floor lamp left just
the rod (color Black instead of Green). Color "sure" answers were never wrong. 10 photos show the failure
mode, not a rate; the January user study is the real test.
