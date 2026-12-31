"""Module 6: find talks by title, speaker, topic or description."""

import re
import unicodedata

import numpy as np

# Where a word is found decides how much it counts.
FIELD_POINTS = {"title": 4, "speaker": 4, "topics": 2, "description": 1}
ORDERS = {"Best match": None, "Most viewed": ("views", False), "Newest": ("year", False),
          "Shortest": ("minutes", True)}


def plain(text):
    """Lower case without accents, so "beyonce" finds "Beyoncé"."""
    letters = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in letters if not unicodedata.combining(c))


def search(catalog, query="", topics=(), years=None, max_minutes=None, order="Best match"):
    """Talks that contain every word of the query, best match first.

    Words match from their beginning ("robot" finds "robots"). Words of up to three letters
    must match completely, otherwise "ai" would also find "air".
    """
    keep = np.ones(len(catalog), dtype=bool)
    points = np.zeros(len(catalog))
    words = re.findall(r"\w+", plain(query))
    if query.strip() and not words:
        keep[:] = False                       # only punctuation, nothing to look for
    fields = {name: catalog[name].map(plain) for name in FIELD_POINTS} if words else {}
    for word in words:
        pattern = rf"\b{word}" + (r"\b" if len(word) <= 3 else "")
        found = np.zeros(len(catalog))
        for name, value in FIELD_POINTS.items():
            found += value * fields[name].str.contains(pattern, regex=True).to_numpy()
        keep &= found > 0
        points += found
    for topic in topics:
        keep &= catalog["topics"].str.split("|").map(lambda own: topic in own).to_numpy()
    if years is not None:
        keep &= catalog["year"].between(*years).to_numpy()
    if max_minutes is not None:
        keep &= (catalog["minutes"] <= max_minutes).to_numpy()

    found = catalog.assign(points=points)[keep]
    column, ascending = ORDERS[order] or ("points", False)
    return found.sort_values([column, "views"], ascending=[ascending, False], kind="stable")
