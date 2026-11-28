import streamlit as st

import components as C
import data_access as da

try:
    _n = int(da.get_eval()["summary"]["evaluated_queries"].iloc[0])
except Exception:
    _n = 0
C.page_open("insights", "Model insights", "How well does it<br><em>actually</em> listen?",
            f"Five recommenders, one fair test. Every figure on this page is read from the saved Module 5 evaluation of {_n:,} queries; nothing is re-tuned or rounded up.")
ev = C.get_eval_or_stop()
S, M, CF = ev["summary"], ev["comparison"], ev["cf"]
BEST = "Transcript-primary (Tags-fallback)"
n_q = int(S["evaluated_queries"].iloc[0])


K = st.segmented_control("Cutoff K (how many recommendations are judged)", [5, 10], default=10, key="ins_k", selection_mode="single") or 10
b = S[S["approach"] == BEST].iloc[0]
st.html(f"""<div class="cols-4" style="margin:1.2rem 0 2.4rem">
<div class="num-block"><div class="big">{b[f'ndcg@{K}']:.3f}</div><div class="cap">NDCG@{K}<br>ranking quality</div></div>
<div class="num-block"><div class="big">{b[f'hit_rate@{K}']:.3f}</div><div class="cap">Hit rate@{K}<br>at least one relevant</div></div>
<div class="num-block"><div class="big">{b[f'precision@{K}']:.3f}</div><div class="cap">Precision@{K}<br>relevant share of the list</div></div>
<div class="num-block"><div class="big">{b[f'recall@{K}']:.3f}</div><div class="cap">Recall@{K}<br>relevant talks recovered</div></div></div>
<p class="legend-note" style="margin-top:-1.4rem;margin-bottom:2rem">Selected model: {BEST}</p>""")

METRICS = [("ndcg", "NDCG", "ranking quality"), ("hit_rate", "Hit rate", "any relevant"), ("precision", "Precision", "list purity"),
           ("recall", "Recall", "coverage"), ("map", "MAP", "ordered precision")]
cards = []
for key, name, sub in METRICS:
    col = f"{key}@{K}"
    items = sorted(((r["approach"].replace(" (Tags-fallback)", ", tag fallback").replace(" (Views)", ""), float(r[col])) for _, r in S.iterrows()),
                   key=lambda x: -x[1])
    cards.append(C.hbar_chart(name, f"@{K} \u00b7 {sub}", items, best_label=BEST.replace(" (Tags-fallback)", ", tag fallback")))
st.html('<div class="cols-2" style="gap:1.4rem">' + "".join(cards) + "</div>")
st.html('<p class="legend-note">Darkest bar = best model for that metric. Bars within a chart share a scale starting at zero.</p>')

st.html('<div class="rule"></div><h2 class="h2">All numbers, <em>side by side</em></h2>')
heads = ["Approach", f"P@{K}", f"R@{K}", f"NDCG@{K}", f"MAP@{K}", f"Hit@{K}"]
rows = []
order = S.sort_values(f"ndcg@{K}", ascending=False)
for _, r in order.iterrows():
    nm = f"<b>{C.esc(r['approach'])}</b>"
    rows.append([nm] + [f"{r[f'{m}@{K}']:.4f}" for m in ("precision", "recall", "ndcg", "map", "hit_rate")])
st.html(C.table(heads, rows, num_cols=range(1, 6), best_row=0))

st.html('<div class="rule"></div><h2 class="h2">The five approaches, <em>in plain words</em></h2>')
desc = {
    "Transcript-only TF-IDF": "Compares the words speakers actually used, including two-word phrases, across 50,000 weighted terms.",
    "Tags-only TF-IDF": "Compares TED\u2019s own topic labels. Easy to explain, but many talks share the same coarse tags.",
    "Combined TF-IDF (50:50)": "Averages transcript and tag similarity with equal weight. Coarse tags dilute the finer transcript signal.",
    "Transcript-primary (Tags-fallback)": "Uses transcript similarity, and falls back to tags for the few talks without a transcript. The selected model.",
    "Popularity Baseline (Views)": "Ignores your query and returns the most-viewed talks. Included only as a floor to beat.",
}
blocks = ""
for i, (_, r) in enumerate(M.iterrows(), 1):
    blocks += (f'<div class="step"><div class="n">0{i}</div><h4>{C.esc(r["approach"])}</h4><p>{desc[r["approach"]]}</p>'
               f'<p class="legend-note">Explainability: {C.esc(r["interpretability"])}<br>Cold start: {C.esc(r["cold_start_behavior"])}</p></div>')
st.html(f'<div class="cols-3">{blocks}</div>')

st.html(f"""<div class="rule"></div><h2 class="h2">Offline scores are <em>not</em> satisfaction</h2>
<div class="callout"><b>What these metrics measure.</b> The dataset has no clicks, ratings or watch histories, so relevance labels are TED\u2019s own
\u201crelated talks\u201d links ({n_q:,} talks have at least one related talk in the catalogue). A high score means the model re-discovers
TED\u2019s editorial neighbours. It does <b>not</b> prove that a particular person will enjoy a recommendation, and a perfect score would
not either. TED\u2019s links are editorial proxies and may reflect curation, recency or metadata overlap. Lexical TF-IDF also cannot connect synonyms
that share no words.</div>""")

st.html('<div class="rule"></div><h2 class="h2">What about <em>collaborative filtering?</em></h2>')
st.html(f"""<div class="callout"><b>Not implemented, and not evaluated.</b> {C.esc(CF['reason'])}</div>""")

with st.expander("How a recommendation is made (TF-IDF and cosine similarity)", expanded=False):
    st.markdown(
        "**TF-IDF** turns each talk into a list of weighted words and two-word phrases. A term counts for more when it is frequent "
        "in that talk and rare across all talks, so common words such as \u201cthe\u201d barely matter.  \n"
        "**Cosine similarity** compares two of those lists by the angle between them. 1 means the same weighted vocabulary, 0 means "
        "nothing in common. It is a closeness score, not a probability that you will like a talk.  \n"
        "**Transcript-primary:** the main signal is the transcript. **Tags fallback:** when a talk has no usable transcript, TED\u2019s topic tags "
        "are used instead, and CURIO says so in the note on that result.  \n"
        "**Shared language** on each recommendation lists the transcript terms with the largest contribution to that exact score "
        "(the elementwise products of the two TF-IDF vectors), so the explanation is the calculation itself.  \n"
        "**Popularity baseline:** ranks every talk by view count regardless of the query. It is the floor each method has to beat.  \n"
        "**Offline evaluation caveat:** the labels are TED\u2019s own related-talk links, not ratings from people. NDCG@10 and hit rate show "
        "agreement with those links; they do not measure satisfaction, and CURIO has no live users to measure."
    )

with st.expander("How each metric is calculated"):
    st.markdown("""
**Precision@K**: relevant talks in the top K, divided by K.  
**Recall@K**: relevant talks in the top K, divided by all known relevant talks for that query.  
**NDCG@K**: rewards relevant talks more when they appear higher; 1.0 is a perfect ordering.  
**MAP@K**: averages precision at each rank where a relevant talk appears.  
**Hit rate@K**: share of queries with at least one relevant talk in the top K.  
The query talk is always excluded from its own candidates, and `related_talk_ids` were never used to build features or similarities.
""")
C.vband("insights", "Numbers you can <em>check.</em>", "Every figure on this page comes from the saved evaluation files.")
C.footer()
