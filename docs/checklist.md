# Implementation checklist

Every requirement of the SpringBoard PDF, and where it is done.
Status: **Done** (run and tested), **Draft** (code exists, not finished or not tested), **To do**.

Two older scripts have names that differ from the PDF's numbering: `milestone1_prepare.py` and
`milestone2_full_eda.py` both belong to the PDF's Milestone 1.

## Milestone 1

| Module | Requirement | Where | Status |
|---|---|---|---|
| 1 | Collect talks with titles, tags, speakers, transcripts | `tedrec/data_collection.py` | Done |
| 1 | Collect user ratings or history | Idiap favourites, same file | Done |
| 1 | Ensure topic diversity and volume | 4,005 talks, 446 subjects | Done |
| 2 | Inspect completeness, missing values, inconsistencies | `milestone2_full_eda.py`, data report | Done |
| 2 | Clean text | `tedrec/preprocessing.py` | Done |
| 2 | Handle missing transcripts or tags | `tedrec/preprocessing.py` | Done |
| 2 | Analyse topics, talk lengths, metadata | `milestone2_outputs/` | Done |
| 2 | Encode categorical features | Topic lists, `speaker_code` | Done |
| 2 | Prepare user-item interactions | `data/processed/favourites.csv` | Done |
| 2 | Initial content metrics (word counts) | `transcript_words` | Done |

## Milestone 2

| Module | Requirement | Where | Status |
|---|---|---|---|
| 3 | TF-IDF vectors | `tedrec/features.py` | Done |
| 3 | Embeddings (Word2Vec) | `tedrec/features.py` | Done |
| 3 | Sparse user-item matrix | `tedrec/features.py` | Done |
| 3 | Document method and parameter choices | `docs/03_features.md` | Done |
| 3 | Visualise feature importance and similarity | `reports/features/` | Done |
| 4 | Content-based filtering | `tedrec/content_based.py` | Done |
| 4 | Collaborative filtering (matrix factorization) | `tedrec/collaborative.py` | Done |
| 4 | Hybrid | `tedrec/hybrid.py` | Done |
| 4 | Train/test split | `tedrec/evaluation.py` | Done |
| 4 | Save trained models | `train.py` | Done |
| 4 | Document hyperparameter choices | `tune.py`, `docs/04_engines.md` | Done |

## Milestone 3

| Module | Requirement | Where | Status |
|---|---|---|---|
| 5 | Precision, Recall, NDCG, MAP | `tedrec/evaluation.py` | Done |
| 5 | Compare approaches, analyse trade-offs | `evaluate.py` | Done |
| 5 | Plots and comparison tables | `reports/evaluation/` | Done |
| 5 | Justify the final model | `docs/05_evaluation.md` | Done |

## Milestone 4

| Module | Requirement | Where | Status |
|---|---|---|---|
| 6 | Streamlit app with inputs, top-N list, explanations | | To do |
| 6 | Screenshots and deployment guide | | To do |
| 7 | README and full documentation | | To do |
| 7 | Presentation slides | | To do |
| 7 | Code on GitHub, reproducible | | To do |
