"""Module 3: Feature Extraction. Turns clean words and favourites into matrices."""

import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from . import config


def fit_tfidf(clean):
    """Learn one vocabulary from summaries and transcripts together."""
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", dtype=np.float32, **config.TFIDF)
    vectorizer.fit(clean["clean_summary"] + " " + clean["clean_transcript"])
    return vectorizer


def fit_tags(clean):
    """Multi-hot encode topics, giving rare topics more weight than common ones (IDF)."""
    topic_lists = clean["topics"].str.split("|").map(lambda ts: [t for t in ts if t])
    encoder = MultiLabelBinarizer(sparse_output=True)
    hot = encoder.fit_transform(topic_lists).astype(np.float32)
    talks_per_tag = np.asarray(hot.sum(axis=0)).ravel()
    idf = np.log((1 + hot.shape[0]) / (1 + talks_per_tag)).astype(np.float32) + 1
    return encoder, idf, normalize(hot @ sparse.diags(idf)).tocsr()


def combine(transcript, summary, tags, weights):
    """Join the three parts so that a dot product equals the weighted sum of cosines."""
    return sparse.hstack([
        np.sqrt(weights["transcript"]) * transcript,
        np.sqrt(weights["summary"]) * summary,
        np.sqrt(weights["tags"]) * tags,
    ]).tocsr().astype(np.float32)


def train_word2vec(clean):
    """Learn word meanings from our own transcripts. One worker keeps it repeatable."""
    texts = (clean["clean_summary"] + " " + clean["clean_transcript"]).str.split().tolist()
    return Word2Vec(texts, seed=config.SEED, workers=1, **config.WORD2VEC)


def word2vec_talk_vectors(model, vectorizer, tfidf):
    """A talk's vector is the TF-IDF weighted average of its word vectors."""
    vocabulary = vectorizer.get_feature_names_out()
    known = np.array([word in model.wv for word in vocabulary])
    word_vectors = np.zeros((len(vocabulary), model.vector_size), dtype=np.float32)
    word_vectors[known] = model.wv[list(vocabulary[known])]
    vectors = tfidf @ word_vectors
    # Remove the direction shared by all talks, which would make every pair look alike.
    return normalize(vectors - vectors.mean(axis=0))


def user_item_matrix(favourites, clean, n_users=None):
    """Sparse matrix: rows are users, columns are talks, 1 means 'favourited'."""
    column = {talk_id: i for i, talk_id in enumerate(clean["talk_id"])}
    rows = favourites["user"].to_numpy()
    columns = favourites["talk_id"].map(column).to_numpy()
    shape = (n_users or rows.max() + 1, len(clean))
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape)
