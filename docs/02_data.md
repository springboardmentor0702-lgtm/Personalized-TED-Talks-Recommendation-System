# 2. Data collection and preprocessing (Modules 1 and 2)

Run it with `python prepare_data.py`. All measured results are in
[reports/data/data_report.md](../reports/data/data_report.md), which the script writes itself.

## Sources and licences

| | Talk catalogue | User favourites |
|---|---|---|
| Name | TED - Ultimate Dataset, now titled "TED Talks Transcripts for NLP" (`miguelcorraljr/ted-ultimate-dataset`) | TED dataset, Idiap Research Institute |
| From | Kaggle | [Zenodo record 4061423](https://zenodo.org/records/4061423) |
| File | `ted_talks_en.csv`, 4,005 talks, 19 columns | `ted_dataset.tar.gz`, 106 MB, September 2012 version |
| Licence | CC BY-NC 4.0 (Kaggle page, checked 30 December 2026). TED's own [usage policy](https://www.ted.com/about/programs-initiatives/ted-talks/ted-talks-usage-policy) puts the talks themselves under CC BY-NC-ND 4.0. | **Contradictory**, see below |

**Licence conflict in the user data.** The Zenodo page says CC BY 4.0. The `COPYRIGHT` file inside
the archive says CC BY-NC-ND 3.0, which forbids commercial use and sharing modified copies. This
project follows the stricter one: the archive, the tables made from it and the trained models are
all listed in `.gitignore`. Only code, totals and charts are published.

**Please cite** N. Pappas and A. Popescu-Belis, "Sentiment Analysis of User Comments for One-Class
Collaborative Filtering over TED Talks", SIGIR 2013. The dataset authors ask for this paper when
the September 2012 version is used.

**Privacy.** User IDs in the source are already one-way hashes. We replace them with plain numbers
(0, 1, 2 ...) and do not use the users' comments.

## Joining the two sources

The two files share no ID, and 291 of the talks have a new title today. For example, "Ken Robinson
says schools kill creativity" is now "Do schools kill creativity?". The words spoken in a talk do
not change, so `match_talks` compares **transcripts**:

1. Turn every transcript into a TF-IDF vector (important words get high numbers).
2. For each 2012 talk, find the catalogue talk with the highest cosine similarity.
3. Accept it if the similarity is at least 0.7.

The threshold is not a delicate choice: every score is either below 0.2 or above 0.7.

**Exception: performances without speech.** The transcript of a dance is only "(Music) (Applause)",
so all performances look identical. Three talks have fewer than 20 spoken words. They are matched
by speaker, and only to other performances without speech. The first version of the code missed
this and matched a light-dance show to a violin duet. A test now guards against it.

**Result:** 1,199 of 1,203 talks matched, each to a different catalogue talk. The other four are
not in the Kaggle catalogue. They are listed in the data report.

## Cleaning the talks

`preprocess` in `tedrec/preprocessing.py` returns one row per talk. `clean_text` does this:

| Step | Example | Why |
|---|---|---|
| Remove notes in brackets (up to 60 characters) | `(Laughter) Robots learn` -> `Robots learn` | They describe the audience, not the subject |
| Remove links and accents | `Beyoncé` -> `Beyonce` | Same word, same spelling |
| Lowercase | `Brain` -> `brain` | Same word, same spelling |
| Remove apostrophe endings | `whale's` -> `whale` | Same reason |
| Remove punctuation and pure numbers | `grew 50 percent!` -> `grew percent` | Carry little meaning alone |
| Remove stop words | `the`, `and`, `just`, `like`, `okay` | Appear in every talk, so they cannot tell talks apart |

A real example (talk 1):

> **Before:** Thank you so much, Chris. And it's truly a great honor to have the opportunity to come to this stage twice
>
> **After:** thank chris truly great honor opportunity come stage twice

**Missing values**

| Problem | How many | What we do |
|---|---|---|
| No spoken words left (music, dance) | 8 talks | Keep. Title, description and topics still describe the talk |
| No subject topic after removing programme names | 2 talks | Keep. The text still describes the talk |
| Missing speaker, description or date | none in this file | Handled anyway, and tested |

**Categorical data.** Topics become a list of 446 subjects. Eleven tags such as `TEDx` and `TED-Ed`
are removed because they name a TED programme, not a subject. Speakers get a number (`speaker_code`).

## Data dictionary

### Used columns of `ted_talks_en.csv`

| Column | Meaning | Used for |
|---|---|---|
| `talk_id` | Unique number of the talk | Joining tables |
| `title`, `description` | Name and short summary | Features, display |
| `speaker_1` | Main speaker | Matching performances, display |
| `topics` | List of tags | Features, topic filter |
| `transcript` | Everything said on stage | Features, matching |
| `related_talks` | Talks TED itself lists as related | **Only** for tuning and testing, never as a feature |
| `views` | Views when the file was made | Fallback when we know nothing about a user |
| `duration`, `published_date`, `event`, `url` | Length in seconds, date, event, link | Filters, display |

Not used: `all_speakers`, `occupations`, `about_speakers`, `recorded_date`, `native_lang`,
`available_lang`, `comments`. Some are explored in the Milestone 2 EDA script.

### `data/processed/talks_clean.csv` (4,005 rows)

| Column | Meaning |
|---|---|
| `talk_id`, `title`, `speaker`, `description`, `url`, `views`, `event` | Tidied copies of the raw columns |
| `topics` | Subjects in lowercase, separated by a vertical bar |
| `minutes`, `year` | Length in minutes and year published |
| `related_ids` | IDs of TED's related talks, separated by a vertical bar |
| `clean_summary` | Cleaned words of title and description |
| `clean_transcript` | Cleaned words of the transcript |
| `speaker_code`, `transcript_words` | Speaker as a number, and word count after cleaning |

### `data/processed/favourites.csv` (128,960 rows)

| Column | Meaning |
|---|---|
| `user` | Anonymous user number, 0 to 12,378 |
| `talk_id` | A talk this user added to their favourites |

### `data/processed/talk_matching.csv` (1,203 rows)

| Column | Meaning |
|---|---|
| `old_title`, `old_speaker` | The talk as listed in 2012 |
| `similarity`, `runner_up` | Transcript similarity of the best and second-best candidate |
| `method` | `transcript`, `speaker` or `not matched` |
| `talk_id`, `title` | The matching talk today, empty if there is none |

## Preventing data leakage

*Leakage* means a model sees information during training that it should only be tested on. The
result is a score that looks good and is not true. These rules apply to Milestones 2 and 3:

1. Favourites are split into training, validation and test **per user**, before any model that
   uses favourites is trained.
2. Settings are chosen on validation data. The test set is used once, at the end.
3. Repeated favourites are removed **before** splitting. Otherwise the same favourite could be in
   both training and test. The raw file has 4,900 such repeats.
4. TED's `related_talks` list is never a feature, because we use it as an answer key.
5. TF-IDF learns only from talk texts, never from favourites.

## Limitations of the data

- **Old user data.** It ends in September 2012. Tastes and the catalogue have changed.
- **Sparse.** Only 0.87% of user-talk pairs are filled, and half the users have 4 favourites or fewer.
- **Only positives.** We know what users liked, never what they disliked.
- **Selected users.** Only people with a public TED profile who used favourites are included.
- **Popularity bias.** The top 10% of talks hold 35% of all favourites.

## Questions your mentor may ask

**Why not match the talks by title?**
TED renamed 291 of them. Exact links and titles found only 823 of 1,203. Transcripts found 1,196, and
the last 3 were performances without speech, matched by speaker.

**How do you know the matching is right?**
Accepted transcript matches score at least 0.77, and the best rejected talk scores 0.19. The best
match beats the runner-up by at least 0.17. No two old talks point to the same new talk.

**The dataset has 134,533 favourites. Why do you use 128,960?**
4,900 rows were repeats. Another 673 belonged to the four talks that are not in the catalogue.

**Why remove "just" and "like"?**
They are filler words in speech. They appear in nearly every transcript and say nothing about its subject.

**Is the user data real?**
Yes. Idiap researchers collected public TED.com profiles in 2012 and anonymised the user IDs.
