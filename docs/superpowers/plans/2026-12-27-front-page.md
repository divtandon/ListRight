# Front page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The page explains the problem, lets anyone run a sample photo without an account, and shows the evidence.
**Architecture:** Guest = no Authorization header (user id 0) on `/analyze?sample=true`, `/write`, `/jobs`; the page always shows the story + lister, with login only for your own photo and saving.
**Tech Stack:** FastAPI, React + TS, TanStack Query, Vitest, pytest.
**Spec:** docs/superpowers/specs/2026-12-27-front-page-design.md

## Global Constraints
- Numbers only from docs/results.md, each labelled "on catalog photos".
- Guests: no `/uploads`, no own-photo `/analyze`, no `/listings`.
- Sample photo from ABO (CC BY 4.0), credited on the page; never the user's photos.

## Review Focus
- Guest posts a photo body to `/analyze` without `sample=true` → 401, nothing decoded.
- Guest polls a logged-in user's job id → 404 (jobs stay per user).
- Logged-in user can still run the sample.
- Access token expires mid-sample → guest flow still works (no LoginNeeded loop).
- Login from the sample view keeps the page usable (no stale sample state).

### Task 1: Guest access on the API
**Files:** Modify `listright/auth.py` (add `user_or_guest`), `listright/api.py` (`/analyze` sample flag, `/write`, `/jobs`, `GET /sample.jpg`); Create `listright/sample.jpg`; Test `tests/test_api.py`.
**Produces:** `GUEST = 0`; `auth.user_or_guest(authorization: str | None) -> int`; `POST /analyze?x&y&sample=true`; `GET /sample.jpg`.
- [ ] Tests: `test_guest_can_analyze_the_sample`, `test_guest_cannot_analyze_own_photo` (401), `test_guest_cannot_upload_or_save` (401), `test_sample_photo_is_served`.
- [ ] Implement; run `pytest tests/test_api.py`; commit.

### Task 2: Page: story, sample, login only when needed
**Files:** Modify `frontend/src/api.ts` (`analyzeSample(x, y)`, `SAMPLE_URL`), `frontend/src/App.tsx` (`Story`, `Evidence`, `Lister` gets `sample: boolean`), `frontend/src/index.css`; Test `frontend/src/App.test.tsx`.
- [ ] Tests: logged-out visitor sees the story and "Try it with a sample photo"; sample lister hides Save and shows "Log in to list your own item"; "Use your own photo" opens login when logged out.
- [ ] Implement; `npx tsc -b && npx vitest run`; screenshots at 2560/1440/390; commit.

### Task 3: Ship
- [ ] Full pytest, e2e, build, push, upload to Space, verify live.
