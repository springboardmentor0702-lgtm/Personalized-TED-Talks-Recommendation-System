"""All charts, drawn in one consistent style and saved as PNG files."""

import matplotlib

matplotlib.use("Agg")   # draw to files, no window needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "legend.frameon": False, "savefig.dpi": 150,
    "savefig.bbox": "tight", "figure.constrained_layout.use": True,
})
THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}")


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def matching_confidence(matches, path):
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    # Rounding can push a perfect match to 1.0000001, which would fall outside the bins.
    similarity = matches["similarity"].clip(0, 1)
    counts, edges = np.histogram(similarity, bins=np.linspace(0, 1, 21))
    bars = axis.bar(edges[:-1] + 0.025, counts, width=0.044, color=BLUE)
    for bar, count in zip(bars, counts):
        if count:
            axis.annotate(f"{count:,}", (bar.get_x() + bar.get_width() / 2, count),
                          xytext=(0, 3), textcoords="offset points", ha="center")
    axis.axvline(0.7, color=MUTED, linewidth=1, linestyle="--")
    axis.annotate("accepted from 0.7", (0.7, counts.max() * 0.6), xytext=(-6, 0),
                  textcoords="offset points", ha="right", color=MUTED)
    axis.set(title="2012 talks either match clearly or not at all",
             xlabel="Transcript similarity to the best match", ylabel="2012 talks", xlim=(0, 1.01))
    save(figure, path)


def favourites_per_user(favourites, path):
    counts = favourites.groupby("user").size()
    labels = ["1", "2-4", "5-9", "10-19", "20-49", "50+"]
    groups = pd.cut(counts, [0, 1, 4, 9, 19, 49, np.inf], labels=labels).value_counts()[labels]
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    bars = axis.bar(labels, groups, width=0.62,
                    color=[MUTED if label in ("1", "2-4") else BLUE for label in labels])
    axis.bar_label(bars, fmt="{:,.0f}", padding=3)
    axis.yaxis.set_major_formatter(THOUSANDS)
    axis.set(title="Most users have few favourites",
             xlabel="Favourites per user (blue: enough to be used for testing)", ylabel="Users")
    save(figure, path)


def favourites_per_talk(favourites, path):
    counts = favourites.groupby("talk_id").size().sort_values(ascending=False).to_numpy()
    tenth = len(counts) // 10
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    positions = np.arange(1, len(counts) + 1)
    axis.plot(positions, counts, color=BLUE, linewidth=2)
    axis.fill_between(positions[:tenth], counts[:tenth], color=BLUE, alpha=0.2, linewidth=0)
    axis.annotate(f"The top 10% of talks hold {counts[:tenth].sum() / counts.sum():.0%} "
                  "of all favourites", (tenth, counts[tenth]), xytext=(18, 40),
                  textcoords="offset points", color=INK)
    axis.grid(axis="y")
    axis.set(title="Some talks are far more popular than others", ylim=0, xlim=0,
             xlabel="Talks, most favourited first", ylabel="Favourites")
    save(figure, path)


def talks_by_year(clean, favourites, path):
    known = clean["talk_id"].isin(favourites["talk_id"])
    years = pd.crosstab(clean["year"], known).reindex(columns=[True, False], fill_value=0)
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.bar(years.index, years[True], width=0.7, color=BLUE, label="Has user favourites")
    axis.bar(years.index, years[False], width=0.7, bottom=years[True], color=ORANGE,
             edgecolor="white", linewidth=1, label="No favourites yet (cold start)")
    axis.grid(axis="y")
    axis.set_xticks(years.index)
    axis.set(title="Talks published after 2012 have no user data",
             xlabel="Year published on TED.com", ylabel="Talks")
    axis.legend(loc="upper left")
    save(figure, path)
