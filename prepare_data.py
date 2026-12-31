"""Milestone 1 (Modules 1 and 2): collect the data, clean it and report on it.

    python prepare_data.py

Reads   ted_talks_en.csv and the Idiap user data (downloaded on the first run)
Writes  data/processed/talks_clean.csv     one clean row per talk
        data/processed/favourites.csv      one row per (user, favourite talk)
        data/processed/talk_matching.csv   how each 2012 talk was matched
        reports/data/                      report and charts
"""

import pandas as pd

from tedrec import charts, config
from tedrec.data_collection import build_favourites, load_talks, match_talks, read_user_data
from tedrec.preprocessing import preprocess

REPORT_DIR = config.REPORTS_DIR / "data"


def table(frame):
    """Write a DataFrame as a Markdown table."""
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    for row in frame.itertuples(index=False):
        cells = [f"{v:,}" if isinstance(v, int) else str(v).replace("|", "/") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(talks, clean, matches, favourites, funnel):
    per_user = favourites.groupby("user").size()
    n_users, n_known = per_user.size, favourites["talk_id"].nunique()
    enough = int((per_user >= config.MIN_FAVOURITES_FOR_TEST).sum())
    rejected = matches[matches["method"] == "not matched"]
    accepted = matches[matches["method"] != "not matched"]
    by_transcript = matches[matches["method"] == "transcript"]
    by_speaker = matches[matches["method"] == "speaker"]
    gap = (by_transcript["similarity"] - by_transcript["runner_up"]).min()
    renamed = accepted[[
        new.lower() not in old.lower() for old, new in zip(accepted["old_title"], accepted["title"])
    ]]
    raw_words = talks["transcript"].str.split().str.len()

    quality = pd.DataFrame([
        ("Talks in the raw file", len(talks)),
        ("Repeated talk IDs", int(talks["talk_id"].duplicated().sum())),
        ("Talks after cleaning", len(clean)),
        ("Talks without a description", int((clean["description"] == "").sum())),
        ("Talks with no words left in the transcript (music, dance)",
         int((clean["transcript_words"] == 0).sum())),
        ("Talks without a subject topic", int((clean["topics"] == "").sum())),
        ("Different subject topics", clean["topics"].str.split("|").explode().replace("", None).nunique()),
        ("Different main speakers", clean["speaker"].nunique()),
        ("Median words per transcript, before cleaning", int(raw_words.median())),
        ("Median words per transcript, after cleaning", int(clean["transcript_words"].median())),
    ], columns=["Check", "Result"])

    text = f"""# Data report

Written by `prepare_data.py`. Do not edit by hand: every number comes from the data.

## 1. Talk catalogue

{table(quality)}

## 2. Matching the 2012 talks

{len(accepted):,} of {len(matches):,} talks from 2012 were found in the catalogue:
{len(by_transcript):,} by transcript and {len(by_speaker)} by speaker.
{len(renamed):,} of them have a different title today.

Among the transcript matches, the weakest has a similarity of {by_transcript['similarity'].min():.2f}. The
strongest rejected talk reaches only {rejected['similarity'].max():.2f}. The best match always beats the
runner-up by at least {gap:.2f}, so no accepted match is a close call.

![Matching confidence](matching_confidence.png)

**Not matched**

{table(rejected[['old_title', 'old_speaker', 'similarity']].round(2))}

**Matched by speaker, because the performance has no spoken words**

{table(by_speaker[['old_title', 'title']])}

## 3. User favourites

{table(funnel)}

{n_known:,} of {len(clean):,} talks have at least one favourite. The other {len(clean) - n_known:,} are
cold-start talks. The user-item table is {len(favourites) / (n_users * n_known):.2%} full, counting only
talks with favourites. The median user has {per_user.median():.0f} favourites, and {enough:,} users have
the {config.MIN_FAVOURITES_FOR_TEST} or more needed for testing.

![Favourites per user](favourites_per_user.png)

![Favourites per talk](favourites_per_talk.png)

![Talks by year](talks_by_year.png)
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "data_report.md").write_text(text, encoding="utf-8", newline="\n")
    charts.matching_confidence(matches[matches["method"] != "speaker"], REPORT_DIR / "matching_confidence.png")
    charts.favourites_per_user(favourites, REPORT_DIR / "favourites_per_user.png")
    charts.favourites_per_talk(favourites, REPORT_DIR / "favourites_per_talk.png")
    charts.talks_by_year(clean, favourites, REPORT_DIR / "talks_by_year.png")


def main():
    print("1. Loading the talk catalogue", flush=True)
    talks = load_talks()
    print("2. Loading the user data", flush=True)
    old_talks, users = read_user_data()
    print("3. Matching 2012 talks by transcript", flush=True)
    matches = match_talks(old_talks, talks)
    favourites, funnel = build_favourites(users, matches)
    print("4. Cleaning the talks", flush=True)
    clean = preprocess(talks)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.PROCESSED_DIR / "talks_clean.csv", index=False)
    favourites.to_csv(config.PROCESSED_DIR / "favourites.csv", index=False)
    matches.round(4).to_csv(config.PROCESSED_DIR / "talk_matching.csv", index=False)
    print("5. Writing the report", flush=True)
    write_report(talks, clean, matches, favourites, funnel)

    print(f"\n{len(clean):,} talks, {matches['talk_id'].notna().sum():,} of {len(matches):,} 2012 talks matched")
    print(funnel.to_string(index=False))
    print(f"\nData:   {config.PROCESSED_DIR}\nReport: {REPORT_DIR / 'data_report.md'}")


if __name__ == "__main__":
    main()
