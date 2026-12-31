"""Milestone 2 (Modules 3 and 4): extract features, train and save the models.

Run prepare_data.py first.

    python train.py            reuses a Word2Vec model that is already saved
    python train.py --fresh    trains Word2Vec again (about 5 minutes)
"""

import tedrec  # noqa: F401  (first, see tedrec/__init__.py)
import argparse
import json
import time

import joblib
import numpy as np
from gensim.models import Word2Vec
from scipy import sparse

from tedrec import charts, config, evaluation, features
from tedrec.collaborative import ALS, borrowing_matrix
from tedrec.content_based import similarity_matrix
from tedrec.preprocessing import load_processed

EXAMPLE_TALKS = [66, 1, 229]   # schools and creativity, climate crisis, stroke of insight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="train Word2Vec again")
    fresh = parser.parse_args().fresh
    start = time.time()

    def step(message):
        print(f"[{time.time() - start:5.1f}s] {message}", flush=True)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.MODELS_DIR
    clean, favourites = load_processed()

    step("3. Feature extraction: TF-IDF and topics")
    vectorizer = features.fit_tfidf(clean)
    transcript = vectorizer.transform(clean["clean_transcript"])
    summary = vectorizer.transform(clean["clean_summary"])
    encoder, idf, tags = features.fit_tags(clean)
    user_item = features.user_item_matrix(favourites, clean)

    word2vec_file = out / "word2vec.model"
    if word2vec_file.exists() and not fresh:
        step("3. Feature extraction: Word2Vec (reusing the saved model)")
        word2vec = Word2Vec.load(str(word2vec_file))
    else:
        step("3. Feature extraction: Word2Vec (the slow part)")
        word2vec = features.train_word2vec(clean)
        word2vec.save(str(word2vec_file))
    talk_vectors = features.word2vec_talk_vectors(word2vec, vectorizer, transcript)

    step("4. Content-based model")
    content = features.combine(transcript, summary, tags, config.CONTENT_WEIGHTS)
    similarity = similarity_matrix(content)

    step("4. Collaborative model (ALS on all favourites)")
    als = ALS(**config.ALS, seed=config.SEED).fit(user_item)

    has_data = np.asarray(user_item.sum(axis=0)).ravel() > 0
    borrowing = borrowing_matrix(similarity, has_data, config.COLD_START_NEIGHBOURS)

    step("Saving models")
    joblib.dump(vectorizer, out / "tfidf_vectorizer.joblib")
    joblib.dump((encoder, idf), out / "tag_encoder.joblib")
    sparse.save_npz(out / "tfidf_transcript.npz", transcript)
    sparse.save_npz(out / "tfidf_summary.npz", summary)
    sparse.save_npz(out / "tag_matrix.npz", tags)
    sparse.save_npz(out / "user_item.npz", user_item)
    sparse.save_npz(out / "borrowing.npz", borrowing)
    np.save(out / "word2vec_talks.npy", talk_vectors)
    np.save(out / "content_similarity.npy", similarity)
    np.save(out / "als_item_factors.npy", als.item_factors)
    np.save(out / "als_user_factors.npy", als.user_factors)
    clean.drop(columns=["clean_summary", "clean_transcript"]).to_csv(
        out / "catalog.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "als": config.ALS,
        "alpha": config.HYBRID_ALPHA,
        "cold_start_neighbours": config.COLD_START_NEIGHBOURS,
        "content_weights": config.CONTENT_WEIGHTS,
    }, indent=2))

    step("Drawing feature charts")
    charts.important_words(clean, transcript, vectorizer, EXAMPLE_TALKS,
                           config.REPORTS_DIR / "features" / "important_words.png")
    related, random, limit = charts.related_vs_random(
        similarity, evaluation.related_talk_matrix(clean),
        config.REPORTS_DIR / "features" / "related_vs_random.png", config.SEED)
    print(f"Median similarity: related talks {related:.3f}, random pairs {random:.3f}. "
          f"95% of random pairs are below {limit:.3f}")

    step(f"Done. {len(clean):,} talks, {len(vectorizer.vocabulary_):,} terms, "
         f"{user_item.shape[0]:,} users, {int(user_item.nnz):,} favourites")


if __name__ == "__main__":
    main()
