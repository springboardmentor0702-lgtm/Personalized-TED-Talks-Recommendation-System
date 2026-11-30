
import unittest
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

from app import recommend_talks, metadata, tfidf_matrix


class TestTEDRecommendationSystem(unittest.TestCase):

    def test_dataset_loading(self):
        """Check whether the TED Talk dataset is loaded."""

        self.assertEqual(len(metadata), 4005)

    def test_required_columns(self):
        """Check whether required metadata columns exist."""

        required_columns = [
            "title",
            "speaker_1",
            "topics",
            "description",
            "url"
        ]

        for column in required_columns:
            self.assertIn(column, metadata.columns)

    def test_recommendation_count(self):
        """Check whether the requested number of recommendations is returned."""

        talk_title = metadata.iloc[0]["title"]

        results = recommend_talks(talk_title, top_n=5)

        self.assertEqual(len(results), 5)

    def test_selected_talk_exclusion(self):
        """Check whether the selected talk is excluded."""

        talk_title = metadata.iloc[0]["title"]

        results = recommend_talks(talk_title, top_n=5)

        recommended_titles = results["title"].str.casefold().tolist()

        self.assertNotIn(
            talk_title.casefold(),
            recommended_titles
        )

    def test_similarity_scores(self):
        """Check whether similarity scores are valid."""

        talk_title = metadata.iloc[0]["title"]

        results = recommend_talks(talk_title, top_n=5)

        self.assertTrue(
            results["similarity_score"].between(0, 1).all()
        )

    def test_invalid_title(self):
        """Check how the system handles an unavailable title."""

        results = recommend_talks(
            "This TED Talk Does Not Exist",
            top_n=5
        )

        self.assertTrue(results.empty)


if __name__ == "__main__":
    unittest.main()
