"""Module 1: Data Collection.

Two sources:
  1. ted_talks_en.csv   4,005 talks with metadata and transcripts (Kaggle).
  2. Idiap TED dataset  real, anonymised TED.com user favourites (Zenodo, 2012).

The two sources share no ID, and TED has renamed many talks since 2012, so talks
are matched by comparing their transcripts (see match_talks).
"""

import hashlib
import json
import tarfile
import urllib.error
import urllib.request

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .preprocessing import remove_stage_directions

URL = "https://zenodo.org/api/records/4061423/files/ted_dataset.tar.gz/content"
MD5 = "bae6d5bc8b45689da60bf55d724a4034"
TALKS_JSON = "ted_talks-10-Sep-2012.json"
USERS_JSON = "ted_users-10-Sep-2012.json"
MIN_SPOKEN_WORDS = 20   # below this a transcript is a performance, not a speech
REQUIRED_COLUMNS = {
    "talk_id", "title", "speaker_1", "topics", "description", "transcript", "url",
    "views", "duration", "published_date", "event", "related_talks",
}


def load_talks():
    """Read the talk catalogue and check that it has the columns we need."""
    if not config.TALKS_CSV.exists():
        raise FileNotFoundError(
            f"{config.TALKS_CSV} is missing. Download 'TED - Ultimate Dataset' "
            "(miguelcorraljr/ted-ultimate-dataset) from Kaggle and put "
            "ted_talks_en.csv in the project folder."
        )
    talks = pd.read_csv(config.TALKS_CSV)
    missing = REQUIRED_COLUMNS - set(talks.columns)
    if missing:
        raise ValueError(f"{config.TALKS_CSV.name} lacks columns: {sorted(missing)}")
    return talks


def download_user_data():
    """Download the Idiap archive once, check it is intact, and unpack what we need."""
    folder = config.USER_DATA_DIR
    if (folder / TALKS_JSON).exists() and (folder / USERS_JSON).exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "ted_dataset.tar.gz"
    if not archive.exists():
        print("Downloading the Idiap TED dataset (106 MB) ...", flush=True)
        unfinished = folder / "download.part"
        try:
            urllib.request.urlretrieve(URL, unfinished)
        except urllib.error.URLError as error:
            raise ConnectionError(
                f"Could not download {URL} ({error}). Check your internet connection, or "
                f"download the file in a browser and save it as {archive}."
            ) from error
        unfinished.replace(archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        archive.unlink()
        raise ValueError("The downloaded archive was damaged and has been removed. Run again.")
    with tarfile.open(archive) as tar:
        for name in (TALKS_JSON, USERS_JSON, "COPYRIGHT", "README"):
            data = tar.extractfile(f"TED_dataset/{name}").read()
            (folder / name).write_bytes(data)


def read_user_data():
    """Return the 2012 talks as a table and the users as a list of dictionaries."""
    download_user_data()
    folder = config.USER_DATA_DIR
    raw = json.loads((folder / TALKS_JSON).read_text(encoding="utf-8"))
    users = json.loads((folder / USERS_JSON).read_text(encoding="utf-8"))
    old_talks = pd.DataFrame({
        "old_title": [t["title"][0] for t in raw],     # each title is stored in a list
        "old_speaker": [t["speaker"].strip() for t in raw],
        "transcript": [t["transcript"] or "" for t in raw],
    })
    return old_talks, users


def match_talks(old_talks, talks, threshold=config.MATCH_THRESHOLD):
    """Find each 2012 talk in today's catalogue.

    Input:  old_talks (old_title, old_speaker, transcript) and the talk catalogue.
    Output: one row per 2012 talk with its match, how it was matched, the similarity
            of the best match (0 to 1) and the similarity of the runner-up.

    Talks are matched by transcript. A dance or music performance has no speech, only
    notes like "(Music) (Applause)", so all of them would look identical. Those are
    matched by speaker instead, and only to other performances without speech.
    """
    new_speech = talks["transcript"].fillna("").map(remove_stage_directions)
    old_speech = old_talks["transcript"].map(remove_stage_directions)
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    new = vectorizer.fit_transform(new_speech)
    similarity = (vectorizer.transform(old_speech) @ new.T).toarray()
    best = similarity.argmax(axis=1)
    result = old_talks[["old_title", "old_speaker"]].copy()
    result["similarity"] = similarity.max(axis=1)
    similarity[range(len(best)), best] = -1
    result["runner_up"] = similarity.max(axis=1).clip(min=0)

    silent_talks = talks[new_speech.str.split().str.len() < MIN_SPOKEN_WORDS]
    silent = old_speech.str.split().str.len() < MIN_SPOKEN_WORDS
    talk_ids, methods = [], []
    for position, speaker in enumerate(old_talks["old_speaker"]):
        talk_id, method = None, "not matched"
        if silent.iloc[position]:
            same_speaker = silent_talks[silent_talks["speaker_1"].str.strip() == speaker]
            if len(same_speaker) == 1:
                talk_id, method = same_speaker["talk_id"].iloc[0], "speaker"
        elif result["similarity"].iloc[position] >= threshold:
            talk_id, method = talks["talk_id"].iloc[best[position]], "transcript"
        talk_ids.append(talk_id)
        methods.append(method)
    result["method"] = methods
    result["talk_id"] = pd.array(talk_ids, dtype="Int64")
    result["title"] = result["talk_id"].map(talks.set_index("talk_id")["title"])
    return result


def build_favourites(users, matches):
    """Turn the users' favourite titles into a clean (user, talk_id) table.

    Returns the table and a count of the rows that survive each step.
    """
    accepted = matches[matches["talk_id"].notna()]
    title_to_id = dict(zip(accepted["old_title"], accepted["talk_id"].astype(int)))
    rows = pd.DataFrame(
        [(u["user_id"], title) for u in users for title in u["favorites"]],
        columns=["user_id", "old_title"],
    )
    steps = [("Raw favourites in the Idiap file", rows)]
    rows = rows.drop_duplicates()
    steps.append(("After removing repeated rows", rows))
    rows = rows.assign(talk_id=rows["old_title"].map(title_to_id)).dropna(subset=["talk_id"])
    rows = rows.drop_duplicates(["user_id", "talk_id"])
    steps.append(("After removing talks that are not in the catalogue", rows))

    funnel = pd.DataFrame(
        [(name, len(r), r["user_id"].nunique()) for name, r in steps],
        columns=["step", "favourites", "users"],
    )
    # Replace the long anonymous hash with a simple number: user 0, 1, 2 ...
    favourites = pd.DataFrame({
        "user": rows["user_id"].astype("category").cat.codes,
        "talk_id": rows["talk_id"].astype(int),
    }).sort_values(["user", "talk_id"]).reset_index(drop=True)
    return favourites, funnel
