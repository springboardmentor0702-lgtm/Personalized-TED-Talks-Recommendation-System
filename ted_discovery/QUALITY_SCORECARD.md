# Quality scorecard

Rubric (1-10): 1-3 broken or missing; 4-5 works with significant defects; 6-7 works, tested, with known gaps; 8-9 works, tested broadly, only minor gaps; 10 not awarded (nothing here is independently reviewed). "Before" = baseline build (BASELINE_REPORT.md), scored with the same checks. Scores are my judgement from the evidence listed, not measurements.

| Category | Before | After | Evidence |
|---|---|---|---|
| UI and visual quality | 7 | 8 | Light default as requested; lighter auth glass shows the video; chip and tick contrast fixed; palettes/fonts/videos unchanged. Screenshots reviewed by me only, no external design review |
| User experience | 7 | 8 | Saved talks usable as an input; auth flows unified; no regression in 23-check More-like-this suite or 16-check polish suite |
| Functional completeness | 8 | 8 | Same features; all e2e suites pass; nothing removed except the separate Sign Up page, merged into Login |
| Recommendation correctness | 8 | 8 | Ranking, scores and shared terms identical to baseline in 100 queries; parity unit tests; evaluation untouched. Explanation topic wording nondeterminism exists in both |
| Backend reliability | 7 | 8 | 80x faster liked-talk path with identical output; auth log events; reset schema upgrade test; unit 57 vs 49 |
| Security | 4 | 4 | Unchanged: JS-set session cookie, no IP rate limit, no email verification, reset email untested against a real provider. Not production-secure |
| Performance | 5 | 8 | Liked-talk median 216 ms to about 3 ms, phrase 282 to about 30 ms, memory about 286 MB (272 before) |
| Accessibility | 7 | 7 | Focus walk and contrast audit pass; chip fix; no screen-reader test, no manual keyboard-only usability study (unverified) |
| Responsive behaviour | 7 | 7 | 390/768/1440 px checks; no change; real devices unverified |
| Documentation and deployment readiness | 5 | 7 | README, DEPLOYMENT, SECURITY, TEST_RESULTS, reports; Windows and server deployment unverified |
| Module 6 compliance | 7 | 8 | Report with per-item evidence; req 8 documented but unverified, TED link liveness unverified |

No category is lower than baseline. Baseline contrast audit had 1 real failure in light-OS combos and the baseline auth was not always dark (46/68); the final build passes 68/68 against the earlier always-dark brief. That brief was superseded on 2026-11-28: auth now follows the app theme (e2e `auththeme`).
