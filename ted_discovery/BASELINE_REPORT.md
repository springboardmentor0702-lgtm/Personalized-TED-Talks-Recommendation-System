# BASELINE REPORT (recorded before any code change in this pass)

Date: 2026-11-27. Nothing in `D:\TED Talks` (the original project) was modified; all work is on a copy.

## 1. Which version is the baseline
Two earlier ZIPs were extracted side by side and diffed.

| Version | Auth state | Verdict |
|---|---|---|
| older ZIP (`a`) | Separate `pages/login.py` and `pages/signup.py`, no `mailer.py`, no forgot/reset flow | superseded |
| newer ZIP (`b`) | One unified login page (login / create account / forgot / reset), `mailer.py`, `password_resets` table, reset tokens | **chosen baseline** |

The newer ZIP contains every file of the older one except the deleted `signup.py` page, and adds the reset flow, so nothing from the older ZIP needed to be carried over. A pristine copy of the baseline is kept at `baseline_ted_discovery` (outside the deliverable) and was used for every "before" number below.

## 2. Auth redesign integration check
Integrated into the main app: yes. `app.py` and `config.PAGES` route to the single `login` page, other pages link to it, and reset links arrive as `/login?reset=<token>`.
**Defect found:** the baseline login page contained a light-theme override, so auth was NOT always dark when the app theme was light.

## 3. Baseline test results (actually executed)
| Suite | Result |
|---|---|
| Original project regression tests | 26 passed |
| CURIO unit tests | 49 passed |
| e2e topics | 8/8 |
| e2e polish | 16/16 |
| e2e auth | 17/17 |
| e2e auth2 (restart persistence) | 3/3 |
| e2e auth3 (reset flow, tokens, motion) | 58/58 |
| e2e media (6 videos, no audio) | 26/26 |
| e2e mlt (More Like This) | 0/1 as first run; the failure was the test harness clicking a hidden sidebar link. With the harness fixed (`:visible`), the baseline passes 23/23, so this was a harness bug, not an app bug |
| e2e authdark (auth stays dark in every OS/app theme) | **46/68 failed 22** (real defect, see above) |
| Contrast audit, dark OS (2 combos) | 0 failures |
| Contrast audit, light OS (2 combos) | 1 failure: reset-error field border 1.36:1 against need 3.0 |
| Screenshot run | did not complete: timed out waiting for the removed/renamed `tab_signup` locator in the shoot script |

## 4. Baseline performance
Liked-talk recommendation median 216 ms, phrase 282 ms, all three signals 354 ms, peak RSS 272 MB. The slowness was a regression from the previous polish pass: `get_feature_names_out()` was called once per result (about 95% of request time).

## 5. Known bugs and limitations at baseline
1. Auth not always dark (light override). 
2. Selected multiselect chips were white on pale lilac (1.32:1) under an OS-dark scheme (Streamlit 1.67 uses `[data-tag]`, not baseweb).
3. Per-result vocabulary rebuild made recommendations roughly 80x slower than necessary.
4. Checkbox tick invisible on the dark auth card.
5. Auth glass was heavy and hid the video.
6. Light was not the default theme (user asked for light default).
7. Saved talks could not be used as a "user profile" input on Discover.
8. README_NEW_APP.md, TEST_RESULTS.txt were stale (mention Sign Up page, "no password reset").
9. Session cookie is set by JavaScript, so auth is not production-secure (documented, unchanged).
10. Windows launch untested; no server deployment tested; live TED links not checked from the sandbox; real email delivery untested (no provider available).

## 6. Audit gap
The pixel contrast audit could not exercise the selected-chip state; that defect is covered by a computed-colour e2e test (`chips`) instead.

Note (2026-11-28): the always-dark requirement discussed above was later replaced by a theme-aware auth page; this report describes the baseline as measured at the time.
