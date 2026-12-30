# 3. Feature engineering and vectorization (Module 3)

A computer cannot compare two talks directly. This step turns every talk, and every user's
favourites, into numbers that can be compared. Code: `tedrec/features.py`.
Run it with `python train.py`.

## What we build

| Matrix | Size | A row is | A column is | File in `models/` |
|---|---|---|---|---|
| Transcript TF-IDF | 4,005 x 50,000 | a talk | a word or word pair | `tfidf_transcript.npz` |
| Title + description TF-IDF | 4,005 x 50,000 | a talk | the same words | `tfidf_summary.npz` |
| Topics | 4,005 x 446 | a talk | a topic | `tag_matrix.npz` |
| Word2Vec | 4,005 x 100 | a talk | a learned "meaning" number | `word2vec_talks.npy` |
| User-item | 12,379 x 4,005 | a user | a talk (1 = favourite) | `user_item.npz` |
| Content similarity | 4,005 x 4,005 | a talk | a talk | `content_similarity.npy` |

Most cells of the text and user matrices are zero. They are stored as *sparse* matrices, which keep
only the non-zero cells. The user-item matrix has 49.6 million cells but only 128,960 ones.

## TF-IDF in simple words

*Term frequency - inverse document frequency* gives a word a high number if it is
**frequent in this talk** and **rare in other talks**.

- "people" appears in almost every talk, so it tells us nothing. Low weight.
- "hemisphere" appears often in one talk about a stroke and rarely elsewhere. High weight.

![Most important words of three talks](../reports/features/important_words.png)

The chart also shows a weakness. Names such as "Gillian" (a dancer in Ken Robinson's story) get a high
weight because they are rare. They do little harm: hardly any other talk contains them, so they
hardly affect similarity.

### Settings and reasons

| Setting | Value | Reason |
|---|---|---|
| `ngram_range` | (1, 2) | Single words and pairs. "climate change" means more than "climate" and "change" |
| `max_features` | 50,000 | Keeps the most frequent terms and limits memory |
| `min_df` | 3 | A term in fewer than 3 talks cannot connect talks |
| `max_df` | 0.5 | A term in over half the talks cannot tell them apart |
| `sublinear_tf` | on | Uses 1 + log(count), so repeating a word 50 times does not count 50 times as much |

These are common choices for texts of this length. They were not tuned.

## Cosine similarity

Each talk is an arrow in a space with 50,000 directions. Cosine similarity measures the angle between
two arrows: 1 means the same direction (same words), 0 means nothing in common. It ignores the length
of the arrow, so a 3-minute talk can be compared with an 18-minute one.

**Does it work?** TED lists about 6 related talks for each talk. We use those lists only as an answer key.

![Similarity of related and random pairs](../reports/features/related_vs_random.png)

## Combining transcript, summary and topics

`similarity = 0.8 x transcript + 0.1 x (title + description) + 0.1 x topics`

The weights were chosen by trying all 66 combinations in steps of 0.1 on half of the talks and
measuring how well each one finds TED's related talks. The other half is kept for the final test.

| Transcript | Summary | Topics | NDCG@10 (validation) |
|---|---|---|---|
| **0.8** | **0.1** | **0.1** | **0.403** |
| 1.0 | 0 | 0 | 0.370 |
| 0 | 1.0 | 0 | 0.181 |
| 0 | 0 | 1.0 | 0.191 |

All results: [tuning_content_weights.csv](../reports/tuning_content_weights.csv).

## Why TF-IDF and not Word2Vec?

Word2Vec learns that words are related if they appear in similar sentences, so it can connect "ocean"
and "sea". We trained it on our own transcripts and represent a talk by the weighted average of its words.

| Share of Word2Vec in the similarity | NDCG@10 (validation) |
|---|---|
| **0% (TF-IDF only)** | **0.403** |
| 10% | 0.376 |
| 50% | 0.260 |
| 100% | 0.184 |

TF-IDF wins clearly. A transcript has hundreds of words, so two talks on the same subject share plenty of
exact words. Averaging them all into 100 numbers blurs the details. TF-IDF can also explain itself
("both mention hemisphere"), which Word2Vec cannot. Two limits of this comparison: the Word2Vec model is
small (4,005 texts), and a large pre-trained model such as BERT might do better. BERT was not tested.

## Questions your mentor may ask

**Why is the transcript worth so much more than the topics?**
It has about 680 useful words per talk, and topics only about 8 broad labels. Topics still help a little,
which is why they keep 10%.

**Is TF-IDF machine learning?**
It learns the vocabulary and word weights from data, but has no training goal. The learned models in this
project are Word2Vec and the matrix factorization in Module 4.

**Could the answer key be circular?**
Partly. We do not know how TED chose its related talks. If TED used text similarity too, this test
favours text methods. The main evaluation in Module 5 therefore uses real user favourites.
