# 1. Problem and architecture

## The problem

TED has thousands of talks. A visitor who enjoyed one talk has no easy way to find the next
one they would enjoy. This project builds a system that takes what we know about a person
(talks they liked, topics they chose, or a sentence describing their interests) and returns a
ranked list of talks, with a reason for each.

In machine-learning terms this is a **top-N recommendation problem with implicit feedback**:

- *Top-N*: we do not predict a star rating. We rank all unseen talks and show the best N.
- *Implicit feedback*: we only know which talks people added to their favourites. A missing
  favourite does not mean "disliked". The person may never have seen the talk.

## What we know

| | Information | Source |
|---|---|---|
| **Items** (talks) | Title, speaker, topics, description, full transcript, length, year, views | Kaggle TED catalogue, 4,005 talks, 2006-2020 |
| **Users** | Which talks each anonymous user added to their favourites | Idiap TED dataset, 12,379 usable users, up to September 2012 |

## Three ways to recommend

| Approach | Idea in one sentence | Good at | Weak at |
|---|---|---|---|
| **Content-based** | "More talks *about* what you liked" | New talks, new users, easy to explain | Only finds more of the same |
| **Collaborative** | "People who liked what you liked also liked this" | Surprising but fitting talks | Talks or users without any favourites (*cold start*) |
| **Hybrid** | Blend both scores | Covers each side's weakness | One more setting to choose (the blend weight) |

**Why this project needs a hybrid.** Our user data stops in 2012, so 2,806 of the 4,005 talks
have no favourites at all. Collaborative filtering alone could never recommend any of them.

## Workflow

This is the workflow from the project specification, with the file that does each step.

```mermaid
flowchart TD
    A["User input / profile<br/>app.py"] --> B["Data preprocessing<br/>tedrec/preprocessing.py"]
    B --> C["Feature extraction<br/>tedrec/features.py"]
    C --> D{"Recommendation engine"}
    D --> E["Content-based filtering<br/>tedrec/content_based.py"]
    D --> F["Collaborative filtering<br/>tedrec/collaborative.py"]
    E --> G["Recommendation scores<br/>tedrec/hybrid.py"]
    F --> G
    G --> H["Ranked recommendations<br/>tedrec/hybrid.py"]
    H --> I["Streamlit user interface<br/>app.py"]
```

`app.py` draws the menu and the sidebar. The pages are in `app_pages/`. The [checklist](checklist.md) shows where
each requirement is met.

## Data flow

The slow work happens once, offline. The app only loads the results, so it can answer quickly.

```mermaid
flowchart LR
    K["ted_talks_en.csv<br/>(Kaggle)"] --> P["prepare_data.py<br/>Modules 1-2"]
    Z["Idiap user data<br/>(Zenodo)"] --> P
    P --> D["data/processed/"]
    D --> T["train.py<br/>Modules 3-4"]
    T --> M["models/"]
    M --> E["evaluate.py<br/>Module 5"] --> R["reports/"]
    M --> S["app.py<br/>Module 6"]
```

## Design decisions

| Decision | Reason |
|---|---|
| Use real user favourites instead of invented users | Test results then describe real people. Invented users would only confirm our own assumptions. |
| Keep data and trained models out of GitHub | The user data's licence does not allow sharing modified copies. Scripts rebuild everything. |
| One small Python file per workflow box | Each part can be read, tested and explained on its own. |
| All settings in `tedrec/config.py` | One place to look, and no hidden numbers in the code. |
| Fixed random seed (42) | The same commands give the same results. |

## Module numbers

Module numbers follow the SpringBoard project PDF: 1 data collection, 2 exploration and
preprocessing, 3 features, 4 recommendation engines, 5 evaluation, 6 Streamlit app,
7 documentation and presentation.
