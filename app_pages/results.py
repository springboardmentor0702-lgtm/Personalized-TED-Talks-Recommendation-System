"""Evaluation dashboard. The results are read from reports/evaluation, written by evaluate.py."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages import common
from tedrec import config

FOLDER = config.REPORTS_DIR / "evaluation"
HYBRID, ALS = "Hybrid (final)", "ALS (collaborative)"
METRICS = {"ndcg": "NDCG", "precision": "Precision", "recall": "Recall", "map": "MAP",
           "coverage": "Coverage"}
MEANING = {
    "ndcg": "Are the right talks near the top of the list?",
    "precision": "How many of the recommended talks are right?",
    "recall": "How many of the hidden favourites were found?",
    "map": "The average precision at each right talk.",
    "coverage": "How much of the catalogue is recommended to at least one user?",
}

st.title("Evaluation")
try:
    models, new_talks, features, history, differences = (
        pd.read_csv(FOLDER / f"{name}.csv")
        for name in ("recommenders", "cold_start", "features", "history", "differences"))
except FileNotFoundError:
    st.error("The evaluation results were not found.")
    st.markdown("Create them in the project folder, then reload this page:")
    st.code("python evaluate.py", language="powershell")
    st.stop()

st.write("We hid 20% of the favourites of real TED users, asked every engine for "
         "recommendations, and counted how many hidden favourites came back.")
at10 = models[models["k"] == 10].set_index("model")
new = new_talks.set_index("model")
with st.container(horizontal=True):
    st.metric("Hybrid, talks with user data", f"{at10.loc[HYBRID, 'ndcg']:.3f}", border=True,
              help="NDCG@10")
    st.metric("ALS, talks with user data", f"{at10.loc[ALS, 'ndcg']:.3f}", border=True,
              help="NDCG@10")
    st.metric("Hybrid, new talks", f"{new.loc[HYBRID, 'ndcg@10']:.3f}", border=True,
              help="NDCG@10")
    st.metric("ALS, new talks", f"{new.loc['ALS alone', 'ndcg@10']:.3f}", border=True,
              help="NDCG@10. ALS has no scores for new talks, so this equals guessing.")

st.header("Talks with user data")
left, right = st.columns([3, 1])
metric = left.segmented_control("Metric", list(METRICS), default="ndcg", required=True,
                                format_func=METRICS.get)
k = right.segmented_control("Length of the list", [5, 10, 20], default=10, required=True)
st.caption(MEANING[metric])
st.altair_chart(common.bar_chart(models[models["k"] == k], "model", metric, highlight=HYBRID,
                                 title=f"{METRICS[metric]}@{k}"))
with st.expander("All numbers as a table"):
    st.dataframe(models.rename(columns={"model": "Model", "k": "K", "hit_rate": "Hit rate",
                                        **METRICS}), hide_index=True)


def verdict(row):
    if row["ci_low"] <= 0 <= row["ci_high"]:
        return "No real difference"
    return "Hybrid is better" if row["ci_low"] > 0 else "Hybrid is worse"


st.subheader("Real difference or luck?")
st.write("If the 95% range contains 0, the difference may be luck.")
st.dataframe(pd.DataFrame({
    "Test": differences["test"].str.capitalize().replace("All talks", "Talks with user data"),
    "Hybrid compared with": differences["hybrid_minus"],
    "NDCG@10 difference": differences["ndcg@10_difference"].map("{:+.3f}".format),
    "95% range": [f"{a:+.3f} to {b:+.3f}" for a, b in
                  zip(differences["ci_low"], differences["ci_high"])],
    "Verdict": differences.apply(verdict, axis=1)}), hide_index=True)

left, right = st.columns(2, gap="large")
with left:
    st.header("New talks")
    st.write("All favourites of 239 talks were hidden, so that every engine meets these talks for "
             "the first time. NDCG@10:")
    st.altair_chart(common.bar_chart(new_talks.rename(columns={"ndcg@10": "ndcg"}), "model",
                                     "ndcg", highlight=HYBRID, title="NDCG@10"))
with right:
    st.header("Text features")
    st.write("How well do the features find the talks that TED itself lists as related? "
             "NDCG@10:")
    st.altair_chart(common.bar_chart(features.rename(columns={"ndcg@10": "ndcg"}), "features",
                                     "ndcg", highlight="TF-IDF blend (final)", title="NDCG@10"))

st.header("Users with few or many favourites")
engines = {HYBRID: common.BLUE, ALS: common.ORANGE, "Content-based": common.AQUA}
lines = history.melt(["known_favourites", "users"], list(engines), "engine", "ndcg")
st.altair_chart(alt.Chart(lines).mark_line(point=alt.OverlayMarkDef(size=70)).encode(
    x=alt.X("known_favourites:N", sort=history["known_favourites"].tolist(),
            title="Favourites the system already knows", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("ndcg:Q", title="NDCG@10", scale=alt.Scale(domain=[0, 1.1 * lines["ndcg"].max()])),
    color=alt.Color("engine:N", title=None, legend=alt.Legend(orient="top"),
                    scale=alt.Scale(domain=list(engines), range=list(engines.values()))),
    tooltip=[alt.Tooltip("engine:N", title="Engine"),
             alt.Tooltip("known_favourites:N", title="Known favourites"),
             alt.Tooltip("users:Q", title="Users", format=","),
             alt.Tooltip("ndcg:Q", title="NDCG@10", format=".3f")],
).properties(height=320))

st.header("Limits")
st.markdown("""
- The favourites end in September 2012, so newer talks are tested only by imitation.
- Favourites have no dates, so they were hidden at random instead of testing the future.
- Only users with at least 5 favourites were tested.
- A good recommendation counts as wrong if the user never favourited that talk.
- No real people have tried the recommendations yet.
""")
