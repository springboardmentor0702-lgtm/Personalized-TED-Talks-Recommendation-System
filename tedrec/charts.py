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


def important_words(clean, transcript, vectorizer, talk_ids, path, n=8):
    """The highest TF-IDF words of a few talks: what the content engine 'sees'."""
    words = vectorizer.get_feature_names_out()
    figure, axes = plt.subplots(1, len(talk_ids), figsize=(10.5, 3.4))
    for axis, talk_id in zip(axes, talk_ids):
        row = int(np.flatnonzero(clean["talk_id"] == talk_id)[0])
        weights = transcript[row].toarray().ravel()
        best = np.argsort(-weights)[:n][::-1]
        axis.barh(words[best], weights[best], height=0.62, color=BLUE)
        axis.set_title(clean["title"].iat[row], fontsize=10)
        axis.tick_params(axis="y", colors=INK, length=0)
        axis.set_xlabel("TF-IDF weight")
    save(figure, path)


def related_vs_random(similarity, related, path, seed):
    """Do talks that TED calls related really get a higher similarity than random pairs?"""
    rng = np.random.default_rng(seed)
    true_pairs = similarity[related]
    a, b = rng.integers(0, len(similarity), (2, len(true_pairs)))
    random_pairs = similarity[a[a != b], b[a != b]]
    bins = np.linspace(0, 0.5, 51)
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    for values, colour, label in ((random_pairs, MUTED, "Random pairs of talks"),
                                  (true_pairs, BLUE, "Pairs TED lists as related")):
        share = np.histogram(values.clip(0, 0.5), bins)[0] / len(values)
        axis.stairs(share, bins, color=colour, linewidth=2, label=label)
        axis.stairs(share, bins, color=colour, alpha=0.15, fill=True)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    axis.set(title="Related talks score clearly higher than random ones", xlim=(0, 0.5), ylim=0,
             xlabel="Content similarity (0 = nothing in common, last step = 0.5 or more)", ylabel="Share of pairs")
    axis.legend()
    save(figure, path)
    return float(np.median(true_pairs)), float(np.median(random_pairs)), \
        float(np.quantile(random_pairs, 0.95))


def blend_weight(blends, chosen, path):
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    axis.plot(blends["alpha"], blends["ndcg"], color=BLUE, linewidth=2, marker="o", markersize=6)
    axis.axvline(chosen, color=MUTED, linewidth=1, linestyle="--")
    axis.annotate(f"chosen: {chosen}", (chosen, blends["ndcg"].min()), xytext=(-6, 0),
                  textcoords="offset points", ha="right", color=MUTED)
    axis.grid(axis="y")
    axis.set(title="Blending beats either engine alone (validation users)",
             xlabel="Weight of collaborative filtering (0 = content only, 1 = collaborative only)",
             ylabel="NDCG@10", ylim=0)
    save(figure, path)


def metric_bars(table, highlight, title, path):
    """One small bar chart per metric (columns), one bar per model (rows)."""
    figure, axes = plt.subplots(1, table.shape[1], sharey=True,
                                figsize=(3.2 + 2.3 * table.shape[1], 0.8 + 0.42 * len(table)))
    colours = [BLUE if name == highlight else "#b5b5b5" for name in table.index]
    for axis, metric in zip(axes, table.columns):
        bars = axis.barh(table.index, table[metric], height=0.62, color=colours)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        axis.set_xlim(0, table[metric].max() * 1.28)
        axis.set_title(metric.split("@")[0].upper() if metric[:2] in ("nd", "ma")
                       else metric.split("@")[0].capitalize(), fontsize=10)
        axis.set_xticks([])
        axis.spines["bottom"].set_visible(False)
        axis.tick_params(axis="y", length=0, colors=INK)
    axes[0].invert_yaxis()
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(figure, path)


def history_lines(table, path):
    """Quality by number of known favourites, for the three engines."""
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    places = np.arange(len(table))
    for name, colour in (("Hybrid (final)", BLUE), ("ALS (collaborative)", ORANGE),
                         ("Content-based", AQUA)):
        axis.plot(places, table[name], color=colour, linewidth=2, marker="o", markersize=6,
                  label=name)
    axis.set_xticks(places, [f"{group}\n{users:,} users"
                             for group, users in zip(table.index, table["users"])])
    axis.grid(axis="y")
    axis.set(title="Which engine is best for which user?", ylim=0,
             xlabel="Favourites the system already knows", ylabel="NDCG@10")
    axis.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.5))
    save(figure, path)
