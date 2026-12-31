# TED Talks Recommendation System

Tell the app which TED Talks, topics or ideas you like. It ranks 4,005 talks for you and explains every
choice. It combines two methods: what a talk is **about** (content-based filtering) and what **people with
similar taste** liked (collaborative filtering).

SpringBoard internship project. Built with Python, scikit-learn, NumPy and Streamlit.

![Hybrid recommendations with reasons](docs/screenshots/hybrid.jpg)

## Results

Tested on hidden favourites of 5,640 real TED users. NDCG@10 is higher when the right talks are near the top.

| Engine | Talks with user data | New talks |
|---|---|---|
| Random | 0.006 | 0.034 |
| Popularity | 0.091 | not tested |
| Content-based | 0.056 | 0.134 |
| Collaborative (ALS) | **0.137** | 0.032 |
| **Hybrid (final model)** | **0.137** | **0.180** |

On talks with user data the hybrid only **ties** with collaborative filtering. We chose it because it also
works for new talks, which are 70% of the catalogue. Compare numbers only within a column. More in
[docs/05_evaluation.md](docs/05_evaluation.md).

## Install

You need Python 3.12 and about 2 GB of free space. The commands are for Windows PowerShell.

```powershell
git clone --branch kashyapanish6373 https://github.com/springboardmentor0702-lgtm/Personalized-TED-Talks-Recommendation-System.git
cd Personalized-TED-Talks-Recommendation-System
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact versions we tested. Use it if a newer version causes problems.

### Get the data

The licences do not let us put the data on GitHub, so you need to get it once:

1. **Talks:** download [TED Talks Transcripts for NLP](https://www.kaggle.com/datasets/miguelcorraljr/ted-ultimate-dataset)
   from Kaggle (free account) and put `ted_talks_en.csv` in the project folder.
2. **User favourites:** nothing to do. `prepare_data.py` downloads them from Zenodo (106 MB).

## Run

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

| Command | What it does | Time |
|---|---|---|
| `prepare_data.py` | Cleans the talks and matches them with the user data | Half a minute, plus the download |
| `train.py` | Creates the features and trains the models | 5 minutes the first time, then 1 minute |
| `streamlit run app.py` | Opens the app at http://localhost:8501 | A few seconds |
| `evaluate.py` (optional) | Repeats the final test | 1 to 2 minutes |
| `tune.py` (optional) | Repeats the search for the best settings | About 12 minutes |
| `-m pytest` (optional) | Runs all 142 automated tests | Half a minute |

## How it works

```mermaid
flowchart LR
    A["Your profile"] --> B["Preprocessing"] --> C["Features<br/>TF-IDF, topics"]
    C --> D["Content-based<br/>engine"]
    A --> E["Collaborative engine<br/>ALS matrix factorization"]
    D --> F["Hybrid score<br/>0.4 x content + 0.6 x collaborative"]
    E --> F
    F --> G["Ranked talks<br/>with reasons"]
```

| Folder or file | Contents |
|---|---|
| `app.py`, `app_pages/` | The Streamlit app |
| `tedrec/` | The recommendation system, one small file per step |
| `prepare_data.py`, `train.py`, `tune.py`, `evaluate.py` | The steps you run |
| `tests/` | Automated tests |
| `reports/` | Result tables and charts |
| `docs/` | Documentation |
| `eda_cleaning.py`, `milestone1_prepare.py`, `milestone2_full_eda.py` and their output folders | Earlier exploration of the dataset |

## Documentation

1. [Problem and architecture](docs/01_problem_and_architecture.md)
2. [Data, cleaning and data dictionary](docs/02_data.md)
3. [Features](docs/03_features.md)
4. [Recommendation engines](docs/04_engines.md)
5. [Evaluation and results](docs/05_evaluation.md)
6. [The app and deployment](docs/06_app.md)
7. [Viva guide: explain the project, questions and answers](docs/07_viva_guide.md)
8. [Presentation slides](docs/TED_Recommender_Slides.pptx), with the words to say in the notes

Also: [requirements checklist](docs/checklist.md) and [test record](docs/test_record.md).

## Limits

- The user data ends in September 2012, so newer talks have no real user data.
- The test hides past favourites. No real people have tried the recommendations yet.
- The catalogue ends in 2020 and contains English transcripts only.

## Data licences

| Data | Licence | What it means here |
|---|---|---|
| Talks (Kaggle) | CC BY-NC 4.0. TED puts the talks themselves under CC BY-NC-ND 4.0 | No commercial use |
| User favourites (Idiap, Zenodo) | Contradictory: Zenodo says CC BY 4.0, the file inside says CC BY-NC-ND 3.0 | We follow the stricter one |

So the data and the trained models are not in this repository. Details: [docs/02_data.md](docs/02_data.md).
This is a student project and is not connected to TED.

Please cite N. Pappas and A. Popescu-Belis, "Sentiment Analysis of User Comments for One-Class Collaborative
Filtering over TED Talks", SIGIR 2013, if you use the user data.
