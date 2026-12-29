"""Module 2: Data Preprocessing. Turns raw talk text into clean words."""

import ast
import re
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from . import config

# Leftovers of contractions ("don't" -> "don") and filler words common in speech.
EXTRA_STOP_WORDS = {
    "don", "didn", "doesn", "isn", "wasn", "aren", "couldn", "wouldn", "shouldn", "won",
    "ain", "hasn", "haven", "hadn", "weren", "let", "ll", "ve", "re",
    "just", "like", "really", "going", "got", "know", "yeah", "okay", "ok", "oh", "um",
    "uh", "thing", "things", "actually", "kind", "lot", "little", "said", "say", "says",
}
STOP_WORDS = ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS

# These tags name a TED programme, not a subject, so they say nothing about interests.
PROGRAMME_TAGS = {
    "ted prize", "ted fellows", "tedx", "tedmed", "tedyouth", "ted-ed", "ted books",
    "ted en español", "tednyc", "ted residency", "ted connects",
}


def remove_stage_directions(text):
    """Drop notes in brackets such as (Laughter) or (Applause). They are not speech."""
    return re.sub(r"\([^)]{1,60}\)", " ", text)


def parse_list(value):
    """Read list-like cells: "['a', 'b']" or "{0: ['a; b']}" -> ['a', 'b']."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if isinstance(parsed, dict):
        parsed = list(parsed.values())
    items = []
    for item in parsed if isinstance(parsed, (list, tuple, set)) else [parsed]:
        for part in item if isinstance(item, (list, tuple, set)) else [item]:
            items += [p.strip() for p in str(part).split(";") if p.strip()]
    return items


def clean_text(text):
    """Lowercase, drop stage directions, punctuation and stop words."""
    if not isinstance(text, str):
        return ""
    text = remove_stage_directions(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)        # links
    text = unicodedata.normalize("NFKD", text)                # é -> e
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"['\u2019](s|t|re|ve|ll|d|m)\b", " ", text)  # it's -> it
    words = re.findall(r"[a-z0-9]+", text)
    return " ".join(
        w for w in words if len(w) > 1 and not w.isdigit() and w not in STOP_WORDS
    )


def interest_topics(value):
    """Topic tags in lowercase, without TED programme names."""
    tags = [t.lower() for t in parse_list(value)]
    return [t for t in tags if t not in PROGRAMME_TAGS]


def preprocess(talks):
    """Return one clean row per talk. Row order defines the item index everywhere."""
    talks = talks.drop_duplicates("talk_id").dropna(subset=["title"]).reset_index(drop=True)
    clean = pd.DataFrame({
        "talk_id": talks["talk_id"],
        "title": talks["title"].str.strip(),
        "speaker": talks["speaker_1"].fillna("Unknown speaker").str.strip(),
        "topics": talks["topics"].map(interest_topics).map("|".join),
        "description": talks["description"].fillna("").str.strip(),
        "url": talks["url"],
        "views": talks["views"],
        "minutes": (talks["duration"] / 60).round(1),
        "year": pd.to_datetime(talks["published_date"], errors="coerce").dt.year,
        "event": talks["event"],
        "related_ids": talks["related_talks"].map(
            lambda v: "|".join(str(k) for k in ast.literal_eval(v))
            if isinstance(v, str) else ""
        ),
        "clean_summary": (talks["title"] + " " + talks["description"].fillna("")).map(clean_text),
        "clean_transcript": talks["transcript"].map(clean_text),
    })
    clean["speaker_code"] = clean["speaker"].astype("category").cat.codes
    clean["transcript_words"] = clean["clean_transcript"].str.split().str.len()
    return clean


def load_processed():
    """Read the clean talks and favourites that prepare_data.py saved."""
    talks_file = config.PROCESSED_DIR / "talks_clean.csv"
    favourites_file = config.PROCESSED_DIR / "favourites.csv"
    if not (talks_file.exists() and favourites_file.exists()):
        raise FileNotFoundError("No processed data yet. Run first: python prepare_data.py")
    # keep_default_na=False keeps empty text as "" instead of turning it into NaN
    return pd.read_csv(talks_file, keep_default_na=False), pd.read_csv(favourites_file)
