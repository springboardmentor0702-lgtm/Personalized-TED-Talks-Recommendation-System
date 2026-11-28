# CURIO polish pass: audit of findings (before changes)

Scope: the existing CURIO codebase (not a rebuild). The original TED project was only read, never modified.

## What already worked (kept, not duplicated)
- Original engine loaded by path; single-signal results identical to the original functions (tested).
- Topic toggles reach the engine; count slider "N talks"; plain-language Advanced settings.
- More Like This contextual to the clicked talk, with Back history; source talk excluded.
- Hashed-password auth, 14-day hashed session tokens, lockout, per-user saved talks; profile, delete account.
- Six videos with posters, lazy loading, reduced-motion handling; pixel contrast audit with 0 failures.

## Gaps found
| # | Area | Finding | Action |
|---|------|---------|--------|
| 1 | Explanations | Cards showed shared tags and a sentence, but no word-level reason for the score | Added "Shared language": the transcript terms with the largest contribution to the exact cosine score (elementwise product of L2-normalised TF-IDF rows). Not invented; unit-tested to sum to the score |
| 2 | Relevance | A bare number such as 0.266 could be read as a probability | Caption "similarity, not a probability" on the top card, relative bar on the rest, footnote explains cosine |
| 3 | Discovery | No serendipity path | Added Surprise Me (random well-formed talk, then the normal engine's neighbours; labelled as a surprise pick) on Discover and on the empty Recommendations state |
| 4 | Library | Saved talks only visible on Profile | Added "Show only my saved talks" filter with an honest empty state |
| 5 | Insights | Metrics and limitations present, but no plain explanation of TF-IDF, cosine, transcript-primary vs tag fallback, popularity baseline | Added an explainer using only facts about the real pipeline and real eval numbers |
| 6 | Media | Contrast audit sampled one video frame | Added scripts/video_readability.py: 12 frames per clip, scrim composited, p95 pixel |
| 7 | Audit | Hover states were not audited | Hover on primary, topic and More like this buttons added to the contrast audit |
| 8 | DB | login_attempts grew without bound; no indexes; expired sessions never purged | Added indexes, 24 h pruning of attempts, deletion of expired sessions |
| 9 | Tests | No test for the new features | Added 2 unit tests and an e2e "polish" part (16 checks) |

## Deliberately not done
- No collaborative filtering or fabricated user signals (the dataset has none).
- No new dependencies, no package upgrades.
- Session cookie is still JavaScript-set, so the app is NOT described as production-secure (see SECURITY_AND_COOKIES.md).
- No extra footage: six clips already cover every page and band; repetition is limited by the page-to-clip map.
- Windows is untested (no Windows environment available).
