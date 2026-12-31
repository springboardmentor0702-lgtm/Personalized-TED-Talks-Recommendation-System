"""A tiny catalogue where the right answers are known, shared by the engine and app tests.

Talks 1-3 are about whales and 4-6 about robots. Users who like whale talk 1 also like
robot talk 4, so only collaborative filtering can discover that link. Talk 3 (whales) and
talk 6 (robots) are new: nobody has favourited them yet.
"""

import numpy as np
import pandas as pd
import pytest

from tedrec import config, features
from tedrec.collaborative import ALS, borrowing_matrix
from tedrec.content_based import ContentBased, similarity_matrix
from tedrec.hybrid import Recommender

WHALE, ROBOT = "whales sing ocean songs deep water", "robots walk metal legs motor control"
CLEAN = pd.DataFrame({
    "talk_id": [1, 2, 3, 4, 5, 6],
    "title": ["Whale songs", "Whale travel", "Whale sleep", "Robot legs", "Robot hands", "Robot eyes"],
    "speaker": ["Ann", "Ann", "Zoë", "Bob", "Bob", "Cy"],
    "topics": ["ocean", "ocean", "ocean", "robots", "robots", "robots"],
    "description": ["Singing in the deep", "A long journey [part 1]", "Do whales dream?",
                    "How machines walk", "How machines grab $5 cups", "How machines see"],
    "url": [f"https://www.ted.com/talks/{i}" for i in range(1, 7)],
    "event": "TED",
    "clean_summary": ["whales sing", "whales travel", "whales sleep",
                      "robots walk", "robots grab", "robots see"],
    "clean_transcript": [WHALE + " choir", WHALE + " migration", WHALE + " night",
                         ROBOT + " stairs", ROBOT + " fingers", ROBOT + " camera"],
    "views": [10, 20, 30, 40, 50, 60],
    "minutes": [5.0, 10.0, 15.0, 5.0, 10.0, 15.0],
    "year": [2008, 2009, 2019, 2008, 2009, 2019],
})
LIKES = [(u, t) for u in range(8) for t in (1, 4)] + [(u, t) for u in range(8, 12) for t in (2, 5)]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setitem(config.TFIDF, "min_df", 1)
    monkeypatch.setitem(config.TFIDF, "max_df", 1.0)
    vectorizer = features.fit_tfidf(CLEAN)
    transcript = vectorizer.transform(CLEAN["clean_transcript"])
    summary = vectorizer.transform(CLEAN["clean_summary"])
    encoder, idf, tags = features.fit_tags(CLEAN)
    similarity = similarity_matrix(
        features.combine(transcript, summary, tags, config.CONTENT_WEIGHTS))
    user_item = features.user_item_matrix(pd.DataFrame(LIKES, columns=["user", "talk_id"]), CLEAN)
    als = ALS(factors=4, reg=0.1, alpha=10, iterations=10).fit(user_item)
    has_data = np.asarray(user_item.sum(axis=0)).ravel() > 0
    return Recommender(
        CLEAN, ContentBased(similarity, transcript, summary, tags, vectorizer, encoder, idf),
        als, user_item, borrowing_matrix(similarity, has_data, 1), alpha=0.5)
