# Milestone 4 — TED Talks Recommendation System (Streamlit)

This folder contains a Streamlit application and a Jupyter notebook walkthrough for deployment.

## 1. Folder contents
- `app/streamlit_app.py`: interactive recommendation UI.
- `notebooks/Milestone_4_Streamlit_Deployment.ipynb`: annotated notebook covering setup, dataset inspection, text preparation, TF-IDF, recommendation testing, saving model artifacts, and app-launch instructions.
- `data/`: put `ted_talks_cleaned.csv` here.
- `models/`: notebook exports the fitted vectorizer and matrix here.
- `requirements.txt`: Python packages.

## 2. Dataset
Copy your cleaned TED dataset (the 4,005-talk dataset used in earlier milestones) to:
`data/ted_talks_cleaned.csv`

The CSV should include a `title` column. Text columns such as `transcript`, `description`, `topics`, `tags`, and speaker columns are optional but useful. The app gracefully fills missing optional columns.

## 3. Install and run (Windows / VS Code)
From the Milestone 4 folder in the terminal:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The browser opens the UI. If the dataset is not found, upload it using the sidebar.

## 4. How the recommendation UI is generated
1. Streamlit creates page layout, sidebar controls, and the talk selector.
2. The app builds text for the chosen strategy (Combined Text, Transcript, or Topics).
3. `TfidfVectorizer` converts each talk into a sparse numerical feature vector.
4. `cosine_similarity` compares the selected talk with all talks.
5. The selected talk is excluded from results and the highest-scoring talks are displayed as recommendation cards with score, speaker, topics, description and link.
6. The app uses caching to avoid rebuilding the TF-IDF matrix unnecessarily during a session.

## 5. Limitations and next steps
This Milestone 4 prototype is content-based, not collaborative filtering. It uses text similarity and does not personalize based on actual user histories or ratings. You can later add profiles, interaction tracking, or hybrid recommendation.
