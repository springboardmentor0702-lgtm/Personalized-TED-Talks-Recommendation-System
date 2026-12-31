# 5. Evaluation and results (Module 5)

Run it with `python evaluate.py` (one to two minutes, after `train.py`). Tables and charts are saved in
[reports/evaluation](../reports/evaluation).

## The short answer

1. For talks that already have user data, the hybrid and ALS are **equally good**. The hybrid does not win.
2. For new talks the hybrid is clearly the best. ALS alone is no better than guessing.
3. The hybrid also recommends a wider variety of talks: 62% of the catalogue instead of 51%.

So the hybrid is the final model because of points 2 and 3, not because it is more accurate everywhere.

## How we test

We hide some favourites, ask each engine for 10 talks, and count how many hidden favourites come back.

| Part of each user's favourites | Used for |
|---|---|
| 70% | Training |
| 10% (validation) | Choosing settings in `tune.py` |
| 20% (test) | The results on this page |

Only the 5,640 users with at least 5 favourites are tested. Once the settings were fixed, the engines learned
from the first two parts together. No setting was changed after seeing the test results. The script was run
again later, to add confidence intervals and to save more decimals, and the scores stayed the same. A run in
an empty folder also gave the same files.

## The metrics

Example: 5 recommendations, the 1st and 4th are right, and the user has 3 hidden favourites.

| Metric | Question it answers | Example |
|---|---|---|
| Precision@K | How many of the K recommendations are right? | 2/5 = 0.40 |
| Recall@K | How many of the hidden favourites did we find? | 2/3 = 0.67 |
| MAP@K | Are the right ones near the top? Average of the precision at each hit | (1/1 + 2/4) / 3 = 0.50 |
| NDCG@K | Same question, but lower places lose value gradually | 0.67 |
| Coverage | How much of the catalogue is recommended to at least one user? | |

This example is also a test in `tests/test_metrics.py`. All four metrics go from 0 to 1.

## Result 1: talks with user data

5,640 users, 1,199 talks, top 10.

| Model | Precision | Recall | NDCG | MAP | Coverage |
|---|---|---|---|---|---|
| Random | 0.004 | 0.009 | 0.006 | 0.003 | 100% |
| Popularity | 0.035 | 0.114 | 0.091 | 0.058 | 3% |
| Content-based | 0.021 | 0.078 | 0.056 | 0.033 | 76% |
| Item-kNN | 0.051 | 0.163 | 0.123 | 0.076 | 60% |
| **ALS** | **0.057** | **0.181** | **0.137** | **0.085** | 51% |
| **Hybrid (final)** | **0.056** | **0.181** | **0.137** | **0.084** | 62% |

![Comparison of all models](../reports/evaluation/recommenders.png)

**Are the differences real or luck?** We draw the users again at random many times and look at the range of the
difference (*bootstrap 95% confidence interval*). If the range contains 0, it may be luck.

| Hybrid compared with | NDCG@10 difference | 95% range | Verdict |
|---|---|---|---|
| ALS | -0.001 | -0.003 to 0.002 | No real difference |
| Item-kNN | +0.014 | 0.009 to 0.018 | Hybrid better |
| Popularity | +0.046 | 0.039 to 0.052 | Hybrid better |
| Content-based | +0.081 | 0.077 to 0.086 | Hybrid better |

**Why are the numbers so low?** Most users have only a few hidden favourites, so even a perfect engine would
reach a precision of 0.34, not 1. Also, a good recommendation counts as wrong if the user never favourited it,
perhaps because they never saw it. The scores are useful for comparing engines, not as a school grade.

Results for K = 5 and K = 20 are in [recommenders.csv](../reports/evaluation/recommenders.csv). ALS and the
hybrid stay very close there too.

## Result 2: new talks

We pretend that 239 talks are brand new by deleting all their favourites, and then try to find who liked them.
These are not the talks that were used to choose the settings. 4,233 users, top 10.

| Model | Precision | Recall | NDCG | MAP |
|---|---|---|---|---|
| Random | 0.022 | 0.042 | 0.034 | 0.015 |
| ALS alone | 0.022 | 0.041 | 0.032 | 0.014 |
| Content-based | 0.065 | 0.167 | 0.134 | 0.079 |
| ALS with borrowed scores | 0.083 | 0.194 | 0.163 | 0.096 |
| **Hybrid (final)** | **0.089** | **0.209** | **0.180** | **0.108** |

![Results for new talks](../reports/evaluation/cold_start.png)

The hybrid beats borrowed ALS scores by 0.017 (95% range 0.014 to 0.020) and content by 0.046 (0.041 to 0.051).
This matters because 2,806 of our 4,005 talks (70%) have no user data.

Do not compare these numbers with Result 1. Here the engines choose from 239 talks, there from 1,199.

## Result 3: text features

Can the features find the talks that TED itself lists as related? 2,003 talks that were not used for tuning.

| Features | Recall@10 | NDCG@10 |
|---|---|---|
| Topics only | 0.196 | 0.189 |
| TF-IDF of title and description | 0.173 | 0.178 |
| Word2Vec of the transcript | 0.170 | 0.175 |
| TF-IDF of the transcript | 0.357 | 0.367 |
| **TF-IDF blend (final)** | **0.395** | **0.398** |

![Results for text features](../reports/evaluation/features.png)

## Result 4: users with few or many favourites

![Results by number of favourites](../reports/evaluation/history.png)

Both ALS and the hybrid already work with 5 favourites or fewer. ALS scores slightly higher in the smallest and
the largest group. We did not check whether these group differences are more than luck.

## Trade-offs and final choice

| Engine | Strong at | Weak at |
|---|---|---|
| Popularity | Simple, no profile needed | Same talks for everybody (3% of the catalogue) |
| Content-based | New talks, wide variety, easy to explain | Finding a user's own favourites |
| ALS | Finding a user's own favourites | Cannot recommend new talks |
| Hybrid | As good as ALS, plus new talks and more variety | More parts to build and explain |

**Final model: hybrid with weight 0.6.** It loses nothing measurable against ALS, and it can recommend the 70%
of talks that ALS cannot.

## Limits of this evaluation

- The favourites end in 2012. Taste may have changed, and we have no user data for later talks. Result 2 imitates
  new talks with older ones.
- Favourites were hidden at random because the data has no dates. A real system predicts the future, which is harder.
- Only users with at least 5 favourites were tested. The results may not hold for people with fewer.
- We only know what people favourited, not what they disliked or never saw.
- Popular talks were easier to discover on TED's website, which helps popularity and ALS in this test.
- No real people have tried the recommendations yet.

## Questions your mentor may ask

**Your hybrid does not beat ALS. Why use it?**
On talks with user data they are equal. But ALS cannot recommend 70% of our catalogue. On new talks the hybrid
scores 0.180 and ALS alone 0.032, which is the same as guessing.

**Why is popularity better than your content-based engine?**
Many users favourite the famous talks. The content engine ignores fame and looks only at the subject. It is still
needed for new talks, topics and free text.

**Are the test scores too good? They are higher than in tuning (0.137 against 0.104).**
That is expected. The test hides 20% of the favourites and validation only 10%, so there are more right answers
to find. The engines also learned from more data. The two numbers should not be compared directly.

**How do you know there is no data leakage?**
Hidden favourites are removed before training, settings were chosen on validation data only, and TED's list of
related talks is used only as an answer key, never as a feature.

**Why not accuracy or RMSE?**
We have no star ratings to predict. We show a ranked list, so we measure the quality of the ranking.
