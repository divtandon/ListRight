# Walkthrough: what was built on 28 Dec, and how to explain it

Each section: what changed, why (the failure that caused it), and the one-sentence answer for a whiteboard.

## 1. Any eBay category: caption the photo, ask eBay

**Before:** ListRight picked among 10 home categories only. A seller's X-wing lamp was "not a home item".

**Now:** Florence-2 (a 0.23B vision model) writes one sentence about the photo; eBay's Taxonomy API
(`getCategorySuggestions`) turns words into categories; `getItemAspectsForCategory` gives that
category's details and their allowed values. All with an app token (OAuth client credentials).

```python
seen = caption(photo)                 # "A bathroom scale sitting on a tiled floor next to a shower."
words = item_words(seen)              # "bathroom scale"
found = ebay.suggest(words)           # [Scales, Bathroom Scales, ...]
```

**Why `item_words`:** eBay's suggestions are a keyword search, so the whole sentence let the scene win
(Art Prints, Shower Curtains for a scale). Cutting the caption where it starts describing the scene
("sitting", "on", "with", "next to") took the right category first from 10 to 17 of 28 real photos.
Two photos got worse ("a robot … in front of a tv" became "robot"); the seller can change the words.

**Three approaches were measured** (scripts/category_eval.py): SigLIP vs all 15,111 category names (4/28
first), caption → eBay (10/28), item words → eBay (17/28). Words beat vectors here because eBay's
category names are short and abstract ("Desk & Shelf Models").

**Whiteboard:** "A captioning model says what it is, eBay's own search says where it goes, and the seller
can correct the words."

## 2. Cost and abuse limits on eBay calls

Guests can type words, and each new word list asks eBay. Limits (`listright/api.py`, `listright/ebay.py`):
60 lookups per visitor per 10 minutes (a deque of timestamps per IP, like a sliding window), a daily budget
per process, answers cached (`lru_cache`), and value lists over 300 are offered but not guessed (so every
guessed list fits the vector cache).

**Whiteboard:** "Per-visitor sliding window, a daily budget, and caching, because eBay's free quota is shared."

## 3. Picking the outline: when a better rule didn't exist

SAM returns 3 masks for one tap. The rule "take the largest that isn't the whole photo" picked a mask
that spilled onto the wall for 3 of 28 real photos (a thin LED lamp, a TV, a glass scale). The right mask
was there each time.

**Tried first:** SAM's stability score (does the mask hold if the cut-off moves). It didn't separate them:
the spilled masks scored 0.20, the correct whole chair 0.14. From one tap, "the chair" and "the chair and
the wall" are equally plausible.

**So the seller picks:** each candidate gets the same second (box) pass, so its preview is exactly what
picking it cuts out. Previews fit a 160 px box and never upscale (a 1 px-wide, 4,000 px-tall mask would
otherwise make a huge image).

**Whiteboard:** "When the model is honestly ambiguous, show the options instead of tuning a rule on 28 photos."

## 4. Extra taps: "part of it" / "not part of it"

SAM's prompt is a list of points with labels, 1 = foreground, 0 = background:

```python
input_points = [[[[x, y], [x2, y2], [x3, y3]]]]   # image -> object -> points -> (x, y)
input_labels = [[[1, 1, 0]]]                      # first tap, one more part, not the wall
```

With more than one point SAM's answer is no longer ambiguous, so it returns one mask, not three
(`multimask_output=False`). The API takes up to 8 extra taps as `more=x,y,1;x,y,0`, checked by a regex
and against the photo size.

**Found by the real-photo eval:** one tap on a sofa cut out the seat cushions only, and a cushion on white
looks like a chair, so the picker was wrongly *sure* (CHAIR). 4–5 taps on the other cushions cut out the
whole sofa (SOFA). One tap on the wall behind the LED lamp left just the rod (color Black, not Green).

**Whiteboard:** "The 'not sure' guarantee assumes the cut-out shows the whole item; extra taps are how the
seller makes that true."

## 5. The writer outside our 10 categories

**Failure (live):** an X-wing listed in "Desk & Shelf Models" got the title "Desk & Shelf Models" and the
description "a versatile piece of furniture". The only confirmed fact was the category name; the small LLM
read "Desk & Shelf" as furniture, and the fact check took "desk" and "shelf" from the same name as what
the item is.

**Fix:** outside our 10, the seller's "What is it?" words are the confirmed fact for what the item is
(`{"Item": "Model of a Fighter Jet"}`), and the title's noun; "furniture" became an object word.
Our 10 keep the measured formula title; the 20-item writer eval didn't change (13/20, 0/20).

**Near-repeats:** "This is a model of a fighter jet. The item is a model of a fighter jet." Both sentences
were kept because the check compared exact words. Now a sentence is dropped if it adds no content word:

```python
words = content_words(sentence)        # set of words minus fillers ("this", "the item", "is", "a")
if words <= said:                      # subset: nothing new
    continue
said |= words
```

**Whiteboard:** "The writer can only state what the seller confirmed, and the seller's own words say what
the item is."

## 6. Real phone photos: the honest result

10 home photos, raw photo vs cut-out vs cut-out after fix taps (docs/results.md):

| | Raw | One tap | After fix taps |
|---|---|---|---|
| Category right | 10/10 | 8/10 | 10/10 |
| Wrong "sure" answers | 0 | 2 | 0 |

The pasted-photo headline (59% → 92.5%) did not carry over to one tap: these photos have one big item in
the middle, so the raw photo is already easy, and one tap missed parts of the sofas. 10 photos show a
failure mode, not a rate.

**Likely question:** "So is the cut-out worth it?" Answer: on cluttered scenes it is (measured on 160
pasted photos), and it is what the photo checks, the listing photo and the color need (the LED lamp's
green wall glow); on clean single-item photos it adds nothing for category, and when it is incomplete it
hurts, which is why the seller can fix it. The January user study will say which case real sellers are in.
