# 4. Recommendation engines (Module 4)

All three engines are called the same way. Code: `tedrec/content_based.py`,
`tedrec/collaborative.py` and `tedrec/hybrid.py`.

```python
from tedrec.hybrid import Recommender

engine = Recommender.load()
result = engine.recommend(liked=[66], engine="hybrid", n=5)   # 66 = Do schools kill creativity?
result.talks     # table: best talk first, with all scores and reasons
result.engine    # which engine really answered
result.note      # a message if something was missing, such as user data
```

`engine` can be `"content"`, `"collaborative"` or `"hybrid"`.

## A. Content-based filtering

**Idea:** recommend talks *about* the same things.

| The user gives | Score of a talk |
|---|---|
| Liked talks | Average similarity to those talks |
| Topics | Cosine similarity between chosen topics and the talk's topics |
| Free text | Cosine similarity between the cleaned text and the talk |

If the user gives several of these, each score is divided by its highest value and then averaged.

## B. Collaborative filtering

**Idea:** recommend talks favourited by people with similar taste. This engine never looks at what a
talk is about.

**Matrix factorization in simple words.** The user-item matrix is a huge table that is 99% empty.
We assume that a few hidden tastes explain it. Every user gets 128 numbers ("how much do I like each
hidden taste") and every talk gets 128 numbers ("how much of each hidden taste do I have"). Multiply
and add them to get a score:

`score(user, talk) = user numbers · talk numbers`

**How ALS finds the numbers** (*alternating least squares*):

1. Start with small random numbers for the talks.
2. Keep the talks fixed and calculate the best numbers for every user. This has an exact solution.
3. Keep the users fixed and calculate the best numbers for every talk.
4. Repeat steps 2 and 3 twelve times.

**A missing favourite is not a dislike.** ALS gives every cell a *confidence*: `1 + alpha` for a
favourite and 1 for an empty cell. So the model works hard to explain favourites, and only gently assumes
that empty cells are zeros. This is the method of Hu, Koren and Volinsky (2008). It is written in plain
NumPy in this project, and a test checks it against the textbook formula.

**New users** do not need retraining. Step 2 is solved once for their likes, which takes milliseconds.

### Settings

ALS settings were chosen by training 64 models and testing them on validation favourites.

| Setting | Meaning | Chosen |
|---|---|---|
| `factors` | Hidden tastes per user and talk | 128 |
| `reg` | Keeps numbers small, which prevents memorising single users | 200 |
| `alpha` | Extra confidence in a favourite | 40 |
| `iterations` | Rounds of steps 2 and 3 | 12 |

The score kept rising slightly with more factors: 192 factors reached NDCG@10 0.103 and 128 reached
0.102. We take the smallest model within 2% of the best score. The best `alpha` was the highest value
tried, so an even higher one might add a little more.

All results: [tuning_als.csv](../reports/tuning_als.csv).

## C. Hybrid

**Idea:** content filtering is safe but narrow, collaborative filtering is surprising but blind to new
talks. Blend them:

`final score = 0.6 x collaborative + 0.4 x content`

Both scores are first stretched to 0-1 for each user (*min-max scaling*), because they are measured on
different scales.

![Effect of the blend weight](../reports/tuning_alpha.png)

| Weight | NDCG@10 | Talks that get recommended to someone |
|---|---|---|
| 0 (content only) | 0.047 | 81% |
| **0.6 (chosen)** | **0.104** | **62%** |
| 0.8 (highest score) | 0.105 | 53% |
| 1.0 (collaborative only) | 0.102 | 50% |

These are validation results. Weights from 0.6 to 0.9 are within 2% of the best score, so we take the one
that recommends the widest variety of talks. The gain over collaborative filtering alone is small. The clear
advantages of the hybrid are variety and new talks. On test data
the small gain disappeared, but both advantages stayed: see [05_evaluation.md](05_evaluation.md).

### New talks (cold start)

2,806 talks have no favourites, so ALS cannot score them. In the hybrid, such a talk **borrows** the
collaborative score of its 20 most similar talks that do have favourites, where closer talks count more.

There is a catch. An average is always less extreme than the numbers it is made of, so borrowed scores
bunch up in the middle, and new talks would rarely reach the top 10. We therefore *stretch* them to the same
mean and spread as the talks with real data.

This was tested by hiding all favourites of 239 talks and trying to win them back:

| | Right answers found (NDCG@10) | New talks in the top 10 |
|---|---|---|
| Without stretching | 0.054 | 2% |
| **With stretching** | **0.087** | **26%** |

In this test 67% of the right answers were new talks. All results:
[tuning_cold_start.csv](../reports/tuning_cold_start.csv).

### When something is missing

| Situation | What happens |
|---|---|
| User chose topics or text but liked nothing | Content-based only, with a note |
| Liked talks have no user data (after 2012) | Content-based only, with a note |
| We know nothing about the user | Most viewed talks, with a note |
| Collaborative engine alone, without usable likes | Empty list and an explanation |
| Unknown talk ID or topic | A clear error message. The app will show it instead of crashing |
| Filters that no talk fits | Empty list and advice |

## Reasons shown to the user

Every reason is calculated from data the engine really used:

- *Similar to "X": both mention brain, hemisphere* - only if the similarity is at least 0.10, which more than
  95% of random pairs do not reach. The words are those that add most to the similarity.
- *214 TED users favourited both this and "X"* - counted in the user-item matrix, shown from 5 users.
- *Matches your topics: ...* and *Mentions your words: ...*

## Training and test data

`evaluation.split_favourites` hides 20% of each active user's favourites for the final test and 10% for
choosing settings. "Active" means at least 5 favourites (5,640 users). Everyone else stays in training.
All settings on this page were chosen on the 10%. The results on the 20% are in
[05_evaluation.md](05_evaluation.md).

The model that is saved for the app is trained on **all** favourites, because hiding data only makes sense
while testing.

## Questions your mentor may ask

**Why matrix factorization and not user-to-user comparison?**
The table is 99% empty and half the users have 4 favourites or fewer, so two users rarely share talks.
Hidden tastes connect users who have no talk in common. We also compared it with Item-kNN, which works
directly on shared favourites: on validation data ALS
reached NDCG@10 0.102 and Item-kNN 0.089, both after tuning.

**What do the hidden tastes mean?**
They have no names. The model finds them itself. That is why the app explains recommendations with shared
users and shared words instead.

**Why is the hybrid not simply 50/50?**
The weight was measured, not guessed. See the curve above.
