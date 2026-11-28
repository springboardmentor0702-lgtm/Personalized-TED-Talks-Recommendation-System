# Changes in this pass (controlled final improvement)

## Changed / added
1. Default theme is now **light** (`theme.DEFAULT_THEME`); OS preference no longer decides it. Toggle still switches.
2. (Superseded by the 2026-11-28 auth pass below.) An earlier brief pinned auth to the dark palette.
3. Auth glass lightened (`rgba(4,1,9,.58)`-`.7`, blur 20px) so the video shows through; auth inputs use a stronger dark fill and dark outer edge for contrast over the bright video shaft.
4. Dark checkbox tick on the auth card; laptop-height compaction of the Create account card.
5. Multiselect chip colours fixed for Streamlit 1.67 (`[data-tag]`).
6. Recommendation speed: vocabulary (`get_feature_names_out`) cached once; liked-talk request 216 ms to 3 ms median.
7. "Use my saved talks" on Discover (saved talks as profile input).
8. Secret-free `curio.auth` log events.
9. New docs: BASELINE_REPORT, MODULE_6_COMPLIANCE_REPORT, QUALITY_SCORECARD, docs/DEPLOYMENT.md, CHANGES; README, SECURITY and TEST_RESULTS refreshed.
10. New tests: unit (vocabulary cached, latency, default light, final regressions), e2e (`chips`, `theme`, `profileinput`, `m6`, `authdark`).

## Bugs fixed (each has a test)
| Bug | Test |
|---|---|
| Auth showed light when app theme was light | e2e `authdark` (46/68 before, 68/68 after) |
| Chip text 1.32:1 in OS-dark | e2e `chips` (2/4 before, 4/4 after) |
| ~95% of request time in per-result vocabulary rebuild | unit tests (vocabulary built once, latency) |
| Invisible checkbox tick on auth card | `authdark` / contrast audit |
| Auth input edge 1.36-1.73:1 over bright video | unit `test_regressions_final`, contrast audit |
| Default theme followed OS | unit + e2e `theme` |
| Audit silently tested the light theme for Discover/Recommendations/Profile after a login view (fresh session) | `test_audit_reapplies_app_theme_after_fresh_session`; audit now re-applies the theme |
| e2e harness: hidden sidebar link clicked; open dropdown hid the Show button | harness fixes (`:visible`, Escape after pick) |

## Not changed
Recommendation ranking and evaluation (verified identical, see QUALITY_SCORECARD), the original project, datasets and models, palettes, fonts, videos, page set (minus the old separate Sign Up page, merged into Login).

## Auth theming pass (2026-11-28) - supersedes the "always dark" rule
The newer brief asked for Login, Create account, Forgot and Reset to follow the app theme with a clearly distinct light mode.
Files changed: `pages/login.py` (no longer pinned dark; loads the light sheet when the theme is light), `styles/auth_light.css` (new), `styles/curio.css` (autofill rule appended),
`tests/test_auth_theme.py` (new), `scripts/e2e_curio.py` (new `auththeme` part; the old `authdark` part is kept but is superseded and now expected to fail), `scripts/contrast_audit.py`, `scripts/auth_shots.py` (new), docs.
Cause of the input glitch: Chrome paints autofilled inputs with its own pale-blue background and dark text, overriding the card's dark fill, which left pale text on a pale field. Fixed with `:-webkit-autofill` rules per theme (inset fill + text-fill colour).
Light vs dark: dark keeps dark glass (`rgba(4,1,9,.58-.7)`), pale text and near-black inputs. Light uses a pale wash over the video, paper glass (`rgba(249,246,254,.68-.8)`), ink text, paper inputs with `#5a3e89` borders and purple-gradient buttons with pale labels.
Unchanged: recommendation engine, ranking, data, saved talks, library, insights, auth backend and session logic, all other pages.
