"""Paths and settings used by every module."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TALKS_CSV = ROOT / "ted_talks_en.csv"
USER_DATA_DIR = ROOT / "data" / "user_data"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42

# A 2012 talk and a catalogue talk are the same if their transcripts are this similar.
# Real scores are all below 0.2 or above 0.7, so any value in between gives the same result.
MATCH_THRESHOLD = 0.7

# TF-IDF
TFIDF = dict(
    max_features=50_000,   # keep the most frequent 50k terms; more only adds noise
    ngram_range=(1, 2),    # single words and pairs such as "climate change"
    min_df=3,              # ignore terms seen in fewer than 3 texts (typos, rare names)
    max_df=0.5,            # ignore terms seen in over half the texts (carry no signal)
    sublinear_tf=True,     # 1 + log(count): the 50th "brain" matters less than the 1st
)

# Word2Vec (trained on our own transcripts)
WORD2VEC = dict(vector_size=100, window=8, min_count=5, sg=1, negative=10, epochs=5)

# How much each part of a talk counts in content similarity.
# Chosen on the validation half of TED's related-talk lists (see tune.py).
CONTENT_WEIGHTS = dict(transcript=0.8, summary=0.1, tags=0.1)

# ALS matrix factorization. Chosen on validation favourites (see tune.py): the smallest
# model within 2% of the best score.
ALS = dict(factors=128, reg=200.0, alpha=40.0, iterations=12)

# Item-kNN is only used for comparison. Tuned the same way, so the comparison is fair.
KNN = dict(neighbours=200, shrink=100.0)

# Final score = ALPHA * collaborative + (1 - ALPHA) * content.
# Chosen on validation favourites: within 2% of the best score, with the widest variety.
HYBRID_ALPHA = 0.6

# A talk with no favourites borrows its collaborative score from this many similar talks.
COLD_START_NEIGHBOURS = 20

# Explanations: only call two talks similar, or mention shared users, above these limits.
CLEARLY_SIMILAR = 0.10
ENOUGH_SHARED_USERS = 5

# A user needs this many favourites to be used for testing.
MIN_FAVOURITES_FOR_TEST = 5
