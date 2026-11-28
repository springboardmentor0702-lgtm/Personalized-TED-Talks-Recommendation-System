# Five-minute demo script

Run locally (`run_windows.bat`). Log in beforehand if you want to show saving; do not show passwords.

1. **Home (20 s).** "CURIO helps you follow a question through 4,005 TED Talks. It reads what speakers said, not just their tags."
2. **Discover (60 s).** Tap two topics (they show a tick), type a phrase, show the single slider ("How many talks would you like us to find?"), open Advanced settings to show the plain-language model choice. Press Show my recommendations.
3. **Recommendations (60 s).** Read one "Why this talk" line aloud and point at the highlighted "Shared language" words: these are the exact transcript terms that produced the score. Point out the similarity score and say it ranks talks against each other, not a rating.
4. **More like this (45 s).** Click it on the second result. Note the source card, that the source is excluded, press Show more talks, then Back.
4b. **Surprise me (20 s).** On Discover, press Surprise me: a random talk becomes the starting point, labelled as a surprise pick.
5. **Save (30 s).** Save a talk, open Profile, show it is kept per account.
6. **Insights (60 s).** Open "How a recommendation is made" (TF-IDF, cosine, tags fallback, popularity baseline), then the evaluation table: transcript-primary NDCG@10 0.3671 against popularity 0.0053 over 4,004 queries.
7. **Limits (30 s), say these first, not when asked.** Relevance labels are TED's related-talk links, not human judgement. No collaborative filtering because the data has no users. Accounts are a local demo, not production-secure.

Backup: a screen recording of steps 2 to 4 in case the machine is slow on first load (the models take a few seconds to load).
