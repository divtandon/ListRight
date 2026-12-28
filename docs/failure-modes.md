# Where ListRight goes wrong

What fails, how often, why, and what's done about it. Every number comes from a script in
`scripts/` or `listright/eval.py`; details are in `docs/results.md`. Measured 24–25 Dec 2026.

Read this first: most numbers come from catalog photos or **catalog items pasted onto
room photos**, which are easier than real phone photos (no shadows, crisp edges). The 50
real phone photos come next, and they will move these numbers.

## 1. The cut-out takes the furniture the item touches (the biggest failure)

On 160 pasted photos, 38 cut-outs (24%) score below 0.8 IoU against the true outline:

| What went wrong | Photos | Example |
|---|---|---|
| **Took too much**: the item plus what it sits on or touches | 30 | pillow + the sofa behind it, side table + the chair next to it, stool + the rug |
| Took too little: only part of the item | 6 | just the pattern of a pillow, just a table top |
| Wrong object | 2 | |

By category: pillows 7, jars 6, tables, planters and stools 5 each.

**Why:** SAM returns three candidate masks per tap. `pick_mask` takes the largest one that
isn't the whole photo, because on the first real chair photo the best-scored mask was only
the backrest. The largest candidate is often the item *plus its neighbour*.

**Why it matters most:** it causes most of the wrong categories (section 2).

**What's done:** cleanup no longer makes this worse (the first version dropped the other jars of a set
and filled the gaps between legs: median IoU 0.87 → 0.94 after the fix). The seller
sees the cut-out before anything else and can tap again.
**Next:** a second "not this part" tap (SAM takes negative points), and re-checking the
"largest mask" rule on the real phone photos before changing it.

## 2. Category: right 92.5% of the time after the cut-out, wrong mostly because of it

On the same 160 photos: 147 right, 12 wrong, 1 "not sure". **10 of the 12 wrong answers
had a bad cut-out** (IoU 0.12–0.59): the pillow merged with a sofa was called a sofa.
The two with a good cut-out were a small sofa called a chair and a lamp called a stool.
Without the cut-out, the same picker is right only 58.9% of the time on these photos.

Also: categories come from a fixed list of 10 home categories. Anything else (a bike, a
toaster) still gets one of the 10, or "not sure" if the margin is small. There is no
"not in our list" answer yet.

## 3. Color says "not sure" most of the time

After the cut-out, color answers for 29 of 115 photos and is right for 26 (89.7%).
That's the intended trade: a wrong color hides the item from buyers who filter by it, while
a blank field only costs the seller one click. But a seller who sees mostly blanks may
decide the tool doesn't help. Real users will tell us which matters more.

Known causes: catalog colors don't always map to one eBay color (about 21% left out of
color scores), Ivory and Cream are mapped to Beige for now, and multi-colored items have
no single right answer.

## 4. Writer: plain or unverifiable descriptions

Titles are a formula of confirmed facts, so they can't invent anything (0/20 with words the
seller didn't confirm). Descriptions come from the LLM and every sentence is fact-checked:

- **7 of 20**: no sentence survived two tries, and the seller gets "Sofa. See photos for details."
  Sofas, stools and tables fail most; the model keeps adding "modern", "plush", "counter height".
- **Unverifiable sentences get through.** The check only knows listed fact words (eBay
  values, catalog colors and materials, brand names, claim words). "With a low back",
  "featuring a lid", "handtufted", and once "ready to ship" passed.
- Common words that are also eBay values ("space", "classic") cut harmless sentences.

The seller sees and can edit the text before saving. A bigger model (Qwen3.5-2B) was tested
and wasn't better (12/20 kept, 10/20 titles with invented words, 40% slower).

## 5. Retrieval (the RAG examples)

97% of the 5 nearest products are the same type. HNSW finds 97.7% of the true 5 nearest.
A wrong-type example can still lend its wording ("desk" for a chair), and the fact check
cuts most of those.

## 6. Running it

| Failure | What happens | Status |
|---|---|---|
| Worker crashes mid-job | job goes back in the queue on restart, up to 3 tries, then onto the failed list | done 25 Dec |
| A photo that crashes the worker every time | after 3 tries it's dead-lettered, not retried forever | done |
| First photo after a restart | was ~6 s slower (model loading); the worker now loads models at start (5 s) | done 25 Dec |
| More than one worker | crash recovery assumes one worker per machine | known limit, noted in code |
| Crash caused by an overloaded dependency | retried at once, no backoff | known limit, noted in code |
| Photo uploaded but never analyzed | storage deletes it after a day (lifecycle rule); at most 10 uploads per user per 5 minutes | done 25 Dec |
| More than 20 jobs waiting | the API says "busy" instead of queueing forever | by design |
| Slow step | each step's time is logged (warm: cut-out 1.4 s on a 12 MP photo, writer 2.8 s, embed 0.1 s) | done 25 Dec |

## 7. The evals themselves

- Pasted photos are an upper bound (see top).
- Items whose catalog photo isn't on white, and white items on white, can't get a true
  outline and are skipped (36 of 196), so white furniture is under-tested.
- Only 1 rug survives into the pasted set (rugs fill the whole catalog photo).
- The CI gate runs on 20 photos with a slack of 1 photo and 0.02 IoU: it catches big
  regressions, not small drifts.
