# CURIO

A cinematic Streamlit front end for the academic project **Personalized TED Talks Recommendation System**.
Content-based recommender: TF-IDF over 4,005 transcripts and 457 topic tags, using the original project's engine and saved models.
The original project files are never modified.

## Run (Windows, not yet tested on Windows)
1. Place this folder anywhere inside the original project tree, for example `D:\TED Talks\ted_discovery_new_app\ted_discovery`.
   The app walks up the folders to find `data_manager.py` and `recommendation_engine.py`. If it lives elsewhere, set
   `TED_PROJECT_ROOT=D:\TED Talks`.
2. `pip install -r requirements.txt` (Streamlit 1.46 or newer; tested on 1.67).
3. Double-click `run_windows.bat`, or run `python -m streamlit run app.py` in this folder with static serving on
   (`--server.enableStaticServing true`, already set in `.streamlit/config.toml`).
The first load takes a few seconds while the similarity matrices load.
On Linux/macOS: `TED_PROJECT_ROOT=/path/to/project python3 -m streamlit run app.py --server.enableStaticServing true`.

## What is here
| Area | Where |
|---|---|
| Pages: Home, Discover, Recommendations, Library, Insights, About, Help, Privacy, Terms, Login (one page: log in, create account, forgot and reset password), Profile | `pages/` |
| Engine wrapper (parity-tested against the original engine) | `recommend.py`, `original.py`, `data_access.py` |
| More Like This, Surprise Me, Back, Show more | `flows.py` |
| Auth (SQLite, scrypt, reset tokens), email sender, saved talks | `auth.py`, `session.py`, `mailer.py`, `data/curio.db` (created on first use; override `CURIO_DB_PATH`) |
| Six videos with posters (no audio) | `static/video/` |
| Tests and audits | `tests/`, `scripts/` |
| Assessment, demo script, security notes, media notes, deployment | `docs/` (see `docs/DEPLOYMENT.md`) |
| Reports for this pass | `BASELINE_REPORT.md`, `MODULE_6_COMPLIANCE_REPORT.md`, `QUALITY_SCORECARD.md`, `TEST_RESULTS.txt`, `CHANGES.md` |

## Behaviour notes
- **Why each talk:** every card lists the topics it shares with your input and the "Shared language" terms: the transcript words/phrases
  with the largest contribution to that exact cosine score (elementwise product of the two L2-normalised TF-IDF vectors). Nothing is generated or guessed.
  Scores are similarities, not probabilities; the top card says so.
- **Surprise Me:** picks a random talk that has a transcript and at least median views, then shows its neighbours using the normal engine. Randomness only chooses the start.
- **Library:** search, topic, year and sort filters, plus "Show only my saved talks".
- Single input signal gives exactly the original engine's output; combined signals are scaled to their best candidate and averaged.
- No collaborative filtering (the dataset has no user-level data). Saved talks are not fed into the ranking.
- **Themes:** light is the default. The toggle switches the app; the Login / Create account / Forgot / Reset page follows the same theme (dark = cinematic dark glass; light = pale glass with ink text and paper inputs, `styles/auth_light.css`). The OS setting does not decide it.
- **Saved talks as input:** on Discover, "Use my saved talks" fills the liked-talk field from your account.
- Palette: only the supplied five light and five dark colours. Fonts: Fraunces, Plus Jakarta Sans, IBM Plex Mono (bundled).

## Authentication: read before sharing
Passwords are salted scrypt hashes; session tokens are hashed, expiring and revocable; five failed logins lock an account for 10 minutes.
**Forgot password:** a 256-bit random single-use token (stored only as a SHA-256 hash) valid for 30 minutes, max 3 requests per hour per account,
a new request invalidates the previous link, and a reset signs out every session. The page answers identically for known and unknown emails.
**Email:** delivery works only if you set `CURIO_SMTP_HOST` (plus `CURIO_SMTP_PORT`, `CURIO_SMTP_SECURITY`, `CURIO_SMTP_USER`, `CURIO_SMTP_PASSWORD`, `CURIO_MAIL_FROM`, `CURIO_PUBLIC_URL`).
It has been tested only against an in-process test SMTP server, NOT a real provider. For local demos set `CURIO_DEV_RESET=1`: links are written to `data/dev_reset_links.txt` instead of emailed, and the UI says so.
**It is not production-secure:** Streamlit cannot set HttpOnly cookies, so the session cookie is written by JavaScript and
is readable by page scripts. There is no email verification. Do not deploy publicly. See `docs/SECURITY_AND_COOKIES.md`.

## Tests (see `TEST_RESULTS.txt` for the actual numbers from the final run)
- Unit: `python -m pytest tests` from this folder (set `TED_PROJECT_ROOT`).
- Browser: start the app on port 8640 with `CURIO_DB_PATH` set, then `python scripts/e2e_curio.py topics|mlt|polish|profileinput|m6|chips|theme|auth|auth2|auth3|auth3b|auththeme|media`.
- Contrast and palette audit: `python scripts/contrast_audit.py` (pixel-based, four OS x app theme combinations).
- Video text readability (12 frames per clip): `python scripts/video_readability.py static/video`.
- Screenshots: `python scripts/shoot_all.py`.

## Known limitations
Windows untested. Page contrast audit runs at desktop width on one video frame per state (clips move); the per-clip readability script covers 12 frames of every video separately. Layout/screenshots at tablet and mobile are visual checks, not part of the contrast audit. Offline evaluation uses TED's
related-talk links as proxy labels. Three of the six clips are reused. Auth is for local demonstration only; reset email unverified against a real provider. Explanation wording for which 3 of several shared topics are named can vary between runs (the original engine's `explain_match` picks from an unordered set); rankings and scores do not vary.
