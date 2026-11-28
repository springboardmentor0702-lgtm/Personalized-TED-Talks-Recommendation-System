# Independent judge / mentor assessment of CURIO

Written to be critical. It contains no scores, because no panel scored this project; every number below is read from the
project's own saved evaluation (`module5_outputs/`) or from the test runs in `TEST_RESULTS.txt`.

## What a reviewer will like
- The recommender is honest. It is TF-IDF over transcripts and topic tags, every result carries a plain explanation (shared topics, similarity) plus the exact transcript terms that drove its cosine score, highlighted, and the app says outright that collaborative filtering was not built because the dataset has no user-level data.
- The offline evaluation is real, not decorative: 4,004 evaluated queries, five approaches, precision, recall, NDCG, MAP and hit rate at 5 and 10 (Insights page). Transcript-primary reaches NDCG@10 0.3671 against 0.0053 for the popularity baseline.
- The front end is unusually finished for a coursework system: six video-led pages, a verified light and dark theme, accounts with saved talks, and a browser test suite that exercises the real engine.

## Weaknesses a critical judge will raise
1. **The evaluation labels are weak.** "Relevant" means "listed in TED's own `related_talk_ids`". That is an editorial or algorithmic signal from TED, not user judgement, and it may itself be content-derived, so the metric partly rewards agreeing with another recommender. There is no human relevance study and no user study.
2. **The production choice is barely better than a simpler one.** Transcript-only scores NDCG@10 0.3669 and transcript-primary 0.3671 (a 0.0002 difference). The fallback exists for five talks with no transcript. Presenting it as a headline win would not survive questioning; present it as "no loss, full coverage".
3. **No collaborative or personalised signal.** There are no ratings or watch histories. The accounts in CURIO store saved talks only; those saves are never fed back into the ranking. A judge may call this "search with a nice skin". The honest answer is that the data cannot support more, but the gap is real.
4. **TF-IDF is a 2000s technique.** Dense embeddings (sentence transformers) were not evaluated. A judge may ask why not, and "scope" is the only available answer.
5. **Multi-signal blending is an engineering choice, not an evaluated one.** With one input the output is identical to the original engine (tested). When liked talks, topics and a phrase are combined, each signal is scaled to its best candidate and averaged. That rule is reasonable but has no offline evaluation behind it.
6. **Authentication is not production-secure** (see `SECURITY_AND_COOKIES.md`). The session cookie is set by JavaScript and is readable by page scripts, there is no email verification and no MFA. Password reset exists (single-use hashed tokens, 30 minutes) but email delivery was only tested against a local test server, not a real provider. It must not be deployed publicly. A security-minded judge will test this first.
7. **Windows has not been tested.** All verification ran on Linux. The launcher and paths are written for Windows but unproven.
8. **Visual risk.** Heavy video can look like a template to a jaded judge, three of the six clips are reused (lotus on three pages, doorway on three), and the footage has no connection to TED content.

## Why it may not stand out
Many cohort projects will have a TF-IDF recommender, a Streamlit UI and a baseline comparison. The differentiators here are polish, honesty about limits and testing. If the demo is only "pick a talk, get six talks", it blends in. It stands out only if the demo shows (a) the explanation on each result, (b) the evaluation table with the popularity baseline, and (c) a candid limitations slide.

## Does the engine show its value?
Yes against the popularity baseline: roughly 70 times higher NDCG@10 and hit rate 0.8871 at 10 against 0.0295. Against a stronger baseline (embeddings, or TED's own recommender) it is untested.

## Is the evaluation defensible?
Partly. The protocol is fair across approaches (same queries, same cutoff, one excluded query), but the ground truth is the weak point (item 1). Defend it as a proxy and say so first.

## Usability
Strengths: toggle topics, one slider in plain words, "More like this" with a Back button, saved talks. Added in the polish pass: Surprise Me, a saved-only Library filter, an Insights explainer. Weaknesses: the Library offers no way to see why a talk matches until you ask for similar talks; Shared language explains lexical overlap only: synonyms and paraphrase are invisible to TF-IDF, so a good match can show few shared words. A first-time visitor must choose between three input styles on Discover; there is no "I did not like this" feedback; the first load takes several seconds while the 4,005 by 4,005 similarity matrices load.

## What to improve before the demo
1. Open with the limitation about relevance labels yourself, then show the table.
2. Rehearse "why not embeddings" and "why is transcript-primary only 0.0002 better" answers.
3. Show More Like This on a talk the audience knows, and read the explanation aloud.
4. Do not demonstrate login on a public network; run locally.
5. Test on the Windows machine you will present from, and keep a recorded fallback.
