# 7. Viva guide

Read this before you present. Every number here comes from the reports in this repository.

## The project in one minute

> TED has thousands of talks, and it is hard to find the next one you would enjoy. The system takes talks,
> topics or a sentence you like and ranks 4,005 talks for you, with reasons.
>
> It has two engines. The content-based engine compares what is said in the talks. The collaborative engine
> learns from 128,960 favourites of 12,379 real TED users. The hybrid blends both.
>
> It was tested by hiding favourites and checking whether the system finds them again. On talks with user
> data the hybrid is as good as collaborative filtering alone. On new talks, which are 70% of the catalogue,
> it is clearly the best: 0.180 against 0.032 for collaborative filtering alone.

## The workflow, box by box

| Box in the diagram | What happens | Example |
|---|---|---|
| User input / profile | The sidebar collects talks, topics and words | "Do schools kill creativity?" |
| Data preprocessing | Remove "(Laughter)", punctuation and common words | "The robots walked!" becomes "robots walked" |
| Feature extraction | Turn each text into numbers with TF-IDF | "robot" gets a high number in a robot talk |
| Content-based filtering | Compare those numbers with cosine similarity | Finds other education talks |
| Collaborative filtering | Find hidden tastes in the user-talk table with ALS | Finds talks that the same people liked |
| Recommendation scores | Stretch both scores to 0-1 and blend them | 0.4 x content + 0.6 x collaborative |
| Ranked recommendations | Sort, leave out known talks, apply filters | Top 10 |
| Streamlit UI | Show talks, reasons and results | `app.py` |

## One recommendation, calculated by hand

Liked: "Do schools kill creativity?" and "My stroke of insight".
Recommended in second place: "How to escape education's death valley" (2013).

| Part | Score | Weight | Score x weight |
|---|---|---|---|
| Content-based | 0.89 | 0.4 | 0.36 |
| Collaborative | 0.81 | 0.6 | 0.49 |
| **Final score** | | | **0.84** |

(0.36 + 0.49 looks like 0.85. The app adds the exact numbers and rounds only once.)

This talk is newer than the user data, so nobody in the data favourited it. It borrowed its collaborative
score from its 20 most similar talks with favourites. The page **Why this talk?** shows all of this live.

## Numbers to remember

| Number | Meaning |
|---|---|
| 4,005 | Talks in the catalogue (2006-2020) |
| 12,379 and 128,960 | Users and their favourites (until September 2012) |
| 1,199 of 1,203 | Talks matched between the two datasets |
| 2,806 (70%) | Talks without any user data |
| 50,000 | Words and word pairs in the TF-IDF vocabulary |
| 128 | Hidden tastes in the ALS model |
| 0.6 | Weight of collaborative filtering in the hybrid |
| 0.137 and 0.137 | NDCG@10 of hybrid and ALS on talks with user data: a tie |
| 0.180 and 0.032 | NDCG@10 of hybrid and ALS on new talks |

## The slides (about 10 minutes)

Open [TED_Recommender_Slides.pptx](TED_Recommender_Slides.pptx). The words to say are in the notes under each
slide. In PowerPoint, press Alt+F5 to see them while you practise. Add your name to the first slide.

Short of time? Show slides 1, 4, 9 and 10, then the demo.

## Demo (about 4 minutes)

1. **Home:** show the catalogue in numbers. Click **Try an example**, then **Get recommendations**.
2. **Hybrid:** read one reason aloud. Move the weight to 0, then to 1, and show how the list changes.
3. **Content-based and Collaborative:** same profile, different lists. Explain why.
4. **Why this talk?** Choose number 2 and walk through the calculation.
5. **Search:** type "artificial intelligence".
6. **Bad input:** open `localhost:8501/details?talk=99999999`. The app explains the problem and does not crash.
7. **Evaluation:** say openly that the hybrid ties with ALS, then show the new talks.

Start the app before the presentation, and keep the screenshots in [06_app.md](06_app.md) as a backup.

## Questions about the whole project

**What is new or difficult here?**
The two datasets had no common ID, and many titles had changed. We matched them by comparing transcripts. The
second challenge was that 70% of the talks have no user data, which we solved with borrowed scores.

**Why did you not just create example users?**
Invented users would only confirm our own assumptions. With real favourites the test says something about real
people.

**What does TF-IDF do?**
It multiplies how often a word appears in a talk (TF) by how rare the word is in all talks (IDF). "robot" is rare
and counts more than twice as much as "person". Words in more than half of the talks, such as "people", are
left out completely.

**What is cosine similarity?**
It compares the direction of two lists of numbers. 1 means the same mix of words, 0 means no word in common. The
length of the talk does not matter.

**What is matrix factorization?**
The user-talk table is 99% empty. We describe every user and every talk with 128 hidden numbers, so that
multiplying them gives high scores for real favourites. The same numbers then score the empty cells.

**Why did a more modern method like Word2Vec lose?**
It averages all words of a talk into 100 numbers, and the telling words get lost. TF-IDF keeps the exact words,
and TED's related talks share exact words. Measured: 0.367 against 0.175.

**Could you use BERT or a large language model?**
Yes, that is a sensible next step for the content engine. It needs more computing power, and we would have to
show with the same test that it is better. We did not try it.

**What would you improve?**
Newer user data, a test with real people, language-model embeddings, and a rule that avoids several very similar
talks in one list.

**How do you know the code is correct?**
142 automated tests, metrics checked against examples worked out by hand, and a full run in an empty folder.
See the [test record](test_record.md).

**What went wrong during the project?**
Several things, and they are listed in the test record. For example, a dance show was matched to a violin duet,
because both transcripts contain only "(Music) (Applause)".

More questions are at the end of each document: [data](02_data.md), [features](03_features.md),
[engines](04_engines.md), [evaluation](05_evaluation.md) and [app](06_app.md).

## My contribution

> **Check this section before you submit it.** Only you know exactly what you did. Change whatever is not right.

| Part | Who |
|---|---|
| Choosing the project, the requirements and the workflow | Me |
| First exploration and preparation of the dataset (`eda_cleaning.py`, `milestone1_prepare.py`, `milestone2_full_eda.py`) | Me, later corrected with AI help |
| First prototype of a recommender based on titles | Me |
| Approving the plan, the data source and the change after each milestone | Me |
| Code in `tedrec/`, `app_pages/` and the run scripts, tests and documents | Written by an AI assistant (Claude Code) following my requirements |

**If you are asked whether you used AI, say yes.** The commits name the assistant as co-author. What counts in the
viva is that you can explain the decisions, so practise with the questions above.
