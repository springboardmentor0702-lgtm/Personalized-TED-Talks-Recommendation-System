"""Module 4a: Content-Based Filtering. 'More talks like the ones you liked.'"""

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .preprocessing import clean_text


def similarity_matrix(vectors):
    """Cosine similarity of every pair of talks. A talk is never similar to itself."""
    similarity = vectors @ vectors.T
    similarity = similarity.toarray() if sparse.issparse(similarity) else np.asarray(similarity)
    similarity = similarity.astype(np.float32)
    np.fill_diagonal(similarity, 0)
    return similarity


class ContentBased:
    def __init__(self, similarity, transcript, summary, tags, vectorizer, tag_encoder, tag_idf):
        self.similarity = similarity
        self.transcript = transcript
        self.summary = summary
        self.tags = tags
        self.vectorizer = vectorizer
        self.tag_encoder = tag_encoder
        self.tag_idf = tag_idf

    def score_likes(self, liked):
        """Average similarity between each talk and the talks the user liked."""
        return self.similarity[liked].mean(axis=0)

    def score_topics(self, topics):
        """Cosine similarity between the chosen topics and each talk's topics."""
        known = [t for t in topics if t in self.tag_encoder.classes_]
        wanted = self.tag_encoder.transform([known]).astype(np.float32)
        wanted = normalize(wanted @ sparse.diags(self.tag_idf))
        return (self.tags @ wanted.T).toarray().ravel()

    def score_text(self, text):
        """Cosine similarity between free text and each talk's summary and transcript."""
        query = self.vectorizer.transform([clean_text(text)])
        scores = 0.5 * (self.summary @ query.T) + 0.5 * (self.transcript @ query.T)
        return scores.toarray().ravel()
