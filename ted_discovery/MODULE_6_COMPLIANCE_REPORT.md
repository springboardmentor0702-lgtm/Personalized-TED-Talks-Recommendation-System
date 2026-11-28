# Module 6 compliance report (Milestone 4: Streamlit interface)

Evidence = a test or screenshot that was actually executed in the final verification run (see `TEST_RESULTS.txt`). Linux sandbox, Streamlit 1.67, Chromium. Windows and server deployment were not tested.

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Interactive web interface using Streamlit | Met | `app.py` with `st.navigation`; 12 pages; e2e suites topics, mlt, polish, m6, theme drive the real UI in a browser |
| 2 | Integration of trained recommendation models | Met, with a stated caveat | The app loads the original project's `data_manager`, saved TF-IDF vectorizers/matrices and calls the original `get_top_k_indices` and `explain_match` (loaded by path, never modified). The scoring arithmetic and the multi-signal blend are mirrored in `recommend.py` and parity-tested against the original engine (`test_parity_with_original_engine_talk`, `test_parity_topics_and_text`). Ranking was also compared with the pre-optimisation build over 100 queries: identical ids, scores and shared terms |
| 3 | Inputs: liked talks, tags, user profile options | Met | m6 A (liked talk), C (tags), D (free phrase), F (all three blended); profile options: saved talks via "Use my saved talks" (e2e `profileinput` 6/6), approach choice in Advanced settings, count slider |
| 4 | Top-N recommendations | Met | m6 E: asking for 3, 8, 15 shows exactly 3, 8, 15; results equal the engine's; liked talk never recommended; no duplicates (`test_no_duplicate_or_self_recommendations`) |
| 5 | Each recommendation shows title, speaker, tags, description, link | Met | m6 checks every card has all five; each link equals the dataset's TED URL and opens in a new tab with `noopener`. Whether those TED URLs still resolve on ted.com was NOT checked (sandbox has no general web access) |
| 6 | Optional explanations | Met | Every card has "Why this talk": shared topics plus "Shared language", the transcript terms with the largest contribution to that exact cosine score (`test_shared_terms_are_real_contributors_and_exclude_source`). Scores are labelled as similarities, not probabilities. Note: which 3 of several shared topics are named comes from the original `explain_match` and can vary run to run |
| 7 | Responsive and user-friendly | Met for the checked widths | m6 G: 1440, 768 and 390 px render with no horizontal scroll or clipped cards; screenshots of every page at three sizes in both themes; contrast audit (4 OS x app theme combinations) and keyboard focus walk. Physical devices not tested |
| 8 | Local and server deployment documentation | Documented, not verified | `README_NEW_APP.md`, `docs/DEPLOYMENT.md`. Local Linux run verified. Windows and server steps are written but untested |
| 9 | Fully functional app | Met for tested flows | 12 e2e suites and 57 unit tests plus the original 26 tests, results in `TEST_RESULTS.txt` |
| 10 | Screenshots with real example recommendations | Met | `screenshots/module6/` (real results for a liked talk, tags and a phrase at desktop, tablet, mobile); `screenshots/` for all pages |

## Evaluation (unchanged by this pass)
Production transcript-primary method NDCG@10 0.3671 vs popularity 0.0053; hit rate@10 0.8871 vs 0.0295 over 4,004 queries. Relevance labels are TED's related-talk links, not human judgement. No collaborative filtering (no user data).
