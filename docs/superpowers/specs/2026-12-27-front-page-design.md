# Front page: say why, then let people try it (27 Dec 2026)

## Why
A first-time visitor (a seller, or a recruiter with 30 seconds) can't tell from today's page why they'd use ListRight: it opens on a login form with one line of text. The page must show the problem, let them try it without an account or their own photo, and show the evidence.

## Goals
- Top of the page: the problem and the fix, side by side, with real numbers and real examples from the 24 Dec head-to-head (`docs/results.md`), not invented ones.
- "Try it with a sample photo": runs the real pipeline live with no login.
- "Use your own photo": log in (as today), then the same lister.
- Lower down: how it decides (three levels), the headline numbers, link to GitHub.

## Non-goals / anti-goals
- No second page or router. No marketing fluff, no claims the results don't back.
- Strangers must not be able to upload files or save listings without an account.
- The user's own photos (research poster in the background) are never used.

## Approaches
1. **One page (picked):** explanation above the lister on the same page. Fewest clicks, least code.
2. Landing page + separate tool page: more product-like, an extra click recruiters may skip, more routing code.

## Decisions
- Sample photo: one ABO catalog product pasted into another ABO room photo (`data/eval/pasted/`, CC BY 4.0, credited on the page). Shipped as `listright/sample.jpg`, served at `/sample.jpg`.
- Guest access: no Authorization header = guest (user id 0). A guest may call `/analyze?sample=true` (server reads its own sample file; any body is ignored), `/write` and `/jobs/{id}`. Guests can't call `/uploads`, `/analyze` with their own photo, or `/listings` (401 as today).
  shortcut: guests are capped only by the existing queue limit (503 when busy), add a per-IP limit if the Space gets abused.
- Guest lister: same `Lister` component with a `sample` flag: the photo is the sample, no "Choose another photo", no Save button; a "Log in to list your own item" prompt where Save would be.
- Comparison numbers (catalog photos, 200 held-out products): free-prompt vision LLM 20.5% non-eBay colors ("wood", "cream", "grey"), 38.7% color right; ListRight 0% non-eBay values, 88.2% right when it fills color in, 98.0% category. Writer: 0/20 titles with unconfirmed words. Each labelled "on catalog photos; phone-photo test pending".

## Left to the builder
Exact copy and layout within the existing label design; which pasted photo (pick one whose category is sure and color is a clear call).
