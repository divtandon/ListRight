# ListRight

**Try it:** https://divtandon-listright.hf.space (the sample photo needs no account).  
**Project report:** [docs/project-report.md](docs/project-report.md) (problem, approach, measured results, limitations).

![ListRight on the sample photo: tap the lamp, it is cut out, the eBay category and filter details are filled in, and the description leaves out details copied from similar products](docs/demo.gif)

*Recorded on the live site with the sample photo (a catalog lamp from Amazon Berkeley Objects, CC BY 4.0, pasted into a room photo). Model steps run on a free CPU, so each one takes a few seconds; the GIF shows the screens, not real-time speed.*

## The problem

eBay buyers don't scroll through everything; they filter: Color = Black, Type = Floor Lamp. An item shows up under a filter only when its listing uses eBay's own value for that detail. Sellers type these details by hand or ask an AI tool, and both often give words the filters don't use ("wood", "cream", "grey" instead of Brown, Beige, Gray) or confident guesses that are wrong. Either way, the buyers looking for exactly that item never see it, or it's described wrongly. A messy phone photo, with a room behind the item, makes both worse.

In a test on 200 catalog products, a vision AI asked "what color?" gave a color that isn't one of eBay's values 1 time in 5, and was right 39% of the time.

## What ListRight does

1. **You tap the item** in your photo, and it's cut out onto white. If the outline is off, pick another of the outlines it found, or tap to add a missed part (a sofa's other cushions) or remove one (the wall).
2. **It checks the photo:** blurry, too dark, or the item too small, each with what to fix.
3. **It suggests the eBay category:** it describes the photo in words, asks eBay which categories fit the item's name, and shows the top 3. You can change the words ("x-wing lamp") and eBay is asked again. Any eBay category works.
4. **It fills in details only from eBay's list, at three levels:** filled in when it's sure, pre-filled with a "Check" stamp when it's likely, or 2 or 3 choices to tap when it can't tell. In testing it never gave a value off eBay's list, and 88% of the colors it filled in were right.
5. **It writes the listing from what you confirmed.** The title is built from your confirmed details, and every sentence of the description is fact-checked: 0 of 20 titles had made-up words.

> **Status (Dec 2026):** live on a free Hugging Face Space (CPU and free GPU time). Most numbers are on catalog photos; the real-phone-photo test so far is small (10 home photos for details, 28 photos for categories; see below). Each number has its date and method in [docs/results.md](docs/results.md).

## How it works (technical)

```mermaid
flowchart LR
  P[Phone photo + tap] --> S[SAM 2.1: cut-out<br/>seller can pick another outline<br/>or add/remove parts]
  S --> C[Photo checks<br/>blur, light, size]
  S --> F[Florence-2: what is it?<br/>item words only]
  F --> E[eBay Taxonomy API<br/>top 3 categories]
  E --> A[eBay's details for<br/>the chosen category]
  S --> V[SigLIP 2 vector]
  V --> D[Pick details from eBay's list<br/>sure / Check / not sure]
  A --> D
  D --> W[Seller confirms] --> T[Title formula +<br/>Qwen3.5-0.8B description<br/>every sentence fact-checked]
  V --> R[pgvector: 5 similar catalog products] --> T
```

1. **Tap the item** → SAM 2.1 tiny returns 3 candidate masks. ListRight takes the largest one that isn't the whole scene (SAM's own top score picked only a part of the chair in 5/5 test photos), runs SAM again with that mask's box, drops specks and fills small holes (real gaps between legs stay open), and puts the item on white. From one tap SAM can't tell "the chair" from "the chair and the wall" (its own scores rate both the same), so the seller sees the other outlines as small previews, and can tap more points: "part of it" or "not part of it". A sofa needs this: one tap gets one cushion.
2. **Photo check** → blurry (Laplacian variance), too dark / washed out (brightness and clipped pixels), too small (resolution), item tiny in the frame (mask area). Each problem has a plain reason.
3. **Category** → Florence-2 base captions the whole photo and the cut-out; the item's words from each ("A bathroom scale sitting on a tiled floor…" → "bathroom scale") go to eBay's Taxonomy API (`getCategorySuggestions`), and the top 3 are shown. eBay's search is by keyword, so the whole sentence let the scene win (Art Prints for a scale). On 28 real photos the right category came first 17 times (whole sentences: 10; SigLIP against all 15,111 category names: 4). eBay's details for the chosen category come from `getItemAspectsForCategory`, cached; required ones must be filled before writing.
4. **Listing details** → SigLIP 2 compares the cut-out with a caption for every value on eBay's list for that category ("a photo of a black chair"). For category and color, a linear correction learned from labelled catalog photos is added and the scores become probabilities. It fills a field only above a threshold chosen so that at most 10% of answers are wrong (Clopper-Pearson bound on a calibration split); otherwise it offers a **conformal prediction set**, a short list that held the right value ~94% of the time on held-out products. Between "sure" and "not sure" is a **likely** band (at most 25% wrong over sure + likely), shown pre-filled with a Check stamp; for color that takes pre-filled answers from about half of products to about 96%. Type is trained per category from labels found in product names and is never marked sure, because those labels are noisy; Material uses a simpler margin rule; Style isn't guessed (it was right 16% of the time). The output can only ever be a value from eBay's list.
5. **Title + description (RAG)** → outside the 10 home categories, the seller's "What is it?" words name the item (the category name "Desk & Shelf Models" once made the writer call an X-wing model furniture). For the 10: the 5 most similar products from a 6,363-product catalog are wording examples (their brands, colors and numbers are removed first). The title is a formula of the confirmed details (Color + Material + Type): a small open LLM (Qwen3.5-0.8B) kept adding details nobody confirmed, and a 2B model was no better. The LLM writes the description from confirmed details only, and `title_check.py` cuts any sentence with a fact word, number or phrase copied from a similar product's name that the seller didn't confirm (one retry, then a plain template; 10/20 descriptions survive on the eval set). Details the similar products have become suggestions that show their source.

## Results so far

**The cut-out is the headline.** 160 held-out products pasted onto busy room photos (easier than real phone photos, so an upper bound until the 50-photo eval):

| | Raw photo | Cut-out first |
|---|---|---|
| Category right (trained picker) | 58.9% | **92.5%** |
| Color right when it answers | 52.6% (19 of 115 answered) | **89.7%** (29 of 115) |

The cut-out matches the true outline with a median IoU of 0.94. Measuring it found a bug in my own cleanup step (it dropped the other jars of a set and filled the gaps between stool legs: 0.87 before the fix). Most remaining mistakes start with a cut-out that also took the sofa or chair the item touches: [docs/failure-modes.md](docs/failure-modes.md). Design and trade-offs: [docs/design.md](docs/design.md).


**On real phone photos (small test, 28 Dec).** 10 of my own photos of home items (5 chairs, 2 lamps, 2 sofas, 1 stool), labelled by me; color only where it is clear (5 photos):

| | Raw photo | Cut-out, one tap | Cut-out after the seller's fix taps |
|---|---|---|---|
| Category right ("sure" answers) | 10/10 | 8/10 | **10/10** |
| Color pre-filled (sure or Check) and right | 3 of 5 | 2 of 3 | **5 of 5** |
| "Sure" answers that were wrong | 0 | 2 (sofas called chairs) | 0 |

The pasted-photo headline above did not carry over to one tap on real photos: the 2 misses are sofas, where one tap cut out only the seat cushions and a cushion on white looks like a chair, so the picker was wrongly *sure*. With extra taps on the other cushions (and one tap to remove the wall behind an LED floor lamp) every answer was right. 10 photos is far too few for percentages; it shows the failure, not a rate.

**"Not sure" makes answers more trustworthy.** Category on 200 clean ABO product photos:

| Margin required | Answers | Correct when it answers |
|---|---|---|
| 0 (always guess) | 100% | 93.0% |
| 0.01 (default) | 88% | 97.2% |
| 0.03 | 66% | 98.5% |

**Color is the weak spot, and the trained correction helps most there.** Held-out ABO products, split by product family so no variant of a test product is in training (904 test products):

| Color | Right overall | Fills in on its own (guaranteed ≤10% wrong) | Right when it fills in | Short list holds the answer | Short list ≤ 3 values |
|---|---|---|---|---|---|
| Zero-shot SigLIP | 63.2% | 0% | n/a | 91.9% | 55.1% |
| + trained correction | 76.4% | 47.9% | 92.1% | 93.6% | 92.8% |

Category on the same split: 89.2% → 95.7% right. Reading pixel colors directly did worse (20.5%), so color stays with SigLIP. These are catalog photos; whether it holds on phone photos is what the 50-photo eval will show.

**Photo checks:** 8/8 real phone photos classified correctly. At full 12 MP, sensor noise made a blurry photo look *sharper* than a sharp one; measuring at 512 px fixed it.

**The fact check earns its place.** During development it caught the writer model copying colors and brands from similar products, adding "Renewed" and "BIFMA", and calling a chair a "Gaming Desk".

Speed on a laptop CPU, models already loaded (25 Dec, 12 MP photo, from the per-step timing in the logs): cut-out 1.4 s, photo checks 0.01 s, image vector 0.1 s, details 0.3 s, top-5 search under 0.01 s, then after the seller confirms: description + fact check 2.8 s. **About 4.6 s per photo.** Building the catalog (6,363 image vectors) took 5 minutes.

## Run locally

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_catalog.py data/abo                 # needs the ABO files in data/abo (see below)
python -m listright.pipeline photo.jpg X Y              # X, Y = where you tap the item, in pixels
pytest
```

The whole app in Docker: page + API, a worker that runs the models, Postgres + pgvector, Redis (job queue) and SeaweedFS (S3-compatible storage the browser uploads photos to with presigned URLs):

```bash
docker compose up -d --build                             # page + API at http://localhost:8000
python scripts/load_catalog_db.py                        # once: copy the catalog into Postgres (needs data/abo)
cd frontend && npx playwright install chromium && npm run e2e   # end-to-end: a real browser signs up, uploads, taps, writes and saves
```

The worker loads the models before taking jobs (they download to `~/.cache/huggingface` the first time, ~3 GB). The local storage container uses dev-only keys (`LOCAL_S3_ACCESS_KEY` / `LOCAL_S3_SECRET_KEY`, defaults in the compose file); its port is bound to 127.0.0.1, so only this laptop can reach it. The hosted app uses AWS S3 instead: set `LISTRIGHT_JWT_SECRET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET` and `S3_REGION` as secrets there. For development, run the API and page separately instead:

```bash
docker compose up -d db                                  # Postgres + pgvector
alembic upgrade head && python scripts/load_catalog_db.py
uvicorn listright.api:app --port 8000                    # API: /analyze, /choices, /write, /health
cd frontend && npm ci && npm run dev                     # page at http://localhost:5173
```

The page asks before it writes: a likely detail is pre-filled with a Check stamp, a close call shows a "Pick one" stamp with 2 or 3 choices, and the title is written only from what the seller confirmed. Without an account you can run the built-in sample photo; your own photo and saving listings need an account.

eBay's standard values come from `python scripts/fetch_ebay_aspects.py` (needs your own eBay developer keys in `.env`) and are saved in `allowed_values/ebay_us.json` (fetched 23 Dec 2026). Without that file, a clearly labelled draft color list in `allowed_values/ebay_us_draft.json` is used.

## Models (all free, run on CPU)

| Job | Model | License |
|---|---|---|
| Cut out the item | `facebook/sam2.1-hiera-tiny` | Apache 2.0 |
| Pick details, find similar items | `google/siglip2-base-patch16-224` | Apache 2.0 |
| Describe the photo in words (for the category) | `florence-community/Florence-2-base` | MIT |
| Write the description | `Qwen/Qwen3.5-0.8B` (the 2B model was slower and no better) | Apache 2.0 |

## Data and credit

This project uses the **Amazon Berkeley Objects (ABO)** dataset, by Collins et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ABO data is downloaded locally and not redistributed in this repo. The catalog is every ABO product in the 10 categories with a photo and an English name: 6,363 products.

> J. Collins, S. Goel, K. Deng, A. Luthra, L. Xu, E. Gundogdu, X. Zhang, T. F. Yago Vicente, T. Dideriksen, H. Arora, M. Guillaumin, J. Malik. *ABO: Dataset and Benchmarks for Real-World 3D Object Understanding.* CVPR 2022. https://amazon-berkeley-objects.s3.amazonaws.com/index.html

## Limitations

Listed honestly as they are found:

- **Scope:** any eBay category can be listed, but the trained, measured parts (sure / likely / not sure, catalog examples for the description) cover only 10 home and furniture categories (chair, sofa, rug, table, wall art, lamp, planter, jar, stool, pillow). Elsewhere, Color and Type are only ever "Check" suggestions, and other details are the seller's to pick from eBay's list.
- **Category from the photo is right in the top 3 only about 6 times in 10** (28 real photos). The seller's words fix most of the rest; the box is there for that.
- **eBay limits:** without eBay keys (or over the daily lookup budget), categories come from a plain word search of eBay's category names, which misses synonyms.
- **Most numbers are on catalog photos.** The real-photo test is 10 home photos (details) and 28 photos (categories), labelled by me: enough to find failures (sofas), not to give rates.
- **One tap isn't always enough:** items made of separate parts (a sofa's cushions) and thin or see-through items (a bike frame, a glass scale) need the seller's extra taps or another outline; with one tap the cut-out can make the picker wrongly sure.
- **Color is weak** (see above).
- **"Standard" is not "required":** for most details (color, type, style) eBay marks its list as recommended (`FREE_TEXT`), so sellers *may* type other words. ListRight sticks to the list because buyers filter by those values; a listing that says "Charcoal" never shows up for buyers who tick "Gray".
- **Look-alike categories get confused:** table vs stool, pillow vs sofa, rug vs sofa.
- **Cut-out:** dark parts on a dark floor (a chair's black base and wheels) are often lost.
- **Fact check limits:** it knows colors, materials, styles, brands, numbers, object nouns, and listed claim words (condition, features like "swivel" or "adjustable", uses like "gaming", size words like "compact"). Phrases it doesn't list still get through, e.g. "with a switch for each socket" copied from similar products.
- **Accounts:** sign-up says when an email already has an account, and has no per-visitor limit yet; visitors without an account are limited only by the job queue (it says "busy" when full). Email verification and per-visitor limits are the fix.
- **Photo check:** a sharp photo of a plain, smooth item can look blurry (few edges).
- **ABO color labels** are often product names ("Scavo Willow"); about 21% couldn't be mapped to one eBay color and are left out of color accuracy.
