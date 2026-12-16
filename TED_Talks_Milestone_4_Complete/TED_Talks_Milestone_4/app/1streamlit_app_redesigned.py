import html
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="TED Talks | Idea Discovery",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Visual system
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #090d1b;
        --panel: #11182b;
        --panel-2: #151f36;
        --line: rgba(166, 181, 220, .14);
        --muted: #9ba8c4;
        --text: #eef2ff;
        --purple: #9b8cff;
        --cyan: #61d9e8;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(102, 76, 210, .18), transparent 34%),
          radial-gradient(ellipse at 90% 8%, rgba(40, 171, 190, .10), transparent 30%),
          var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(9,13,27,.78); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10172a 0%, #0c1222 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.6rem; }
    [data-testid="stSidebar"] * { color: #e8edff; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; color: var(--text); }
    p, label, span, div { }
    .brand {
        display:flex; align-items:center; gap:12px; margin: 0 0 1.3rem 0;
    }
    .brand-mark {
        width:42px; height:42px; border-radius:14px; display:grid; place-items:center;
        background: linear-gradient(135deg,#a18cff,#5c6ee8);
        color:#fff; font-family:Manrope,sans-serif; font-size:21px; font-weight:800;
        box-shadow: 0 8px 24px rgba(116,95,232,.28);
    }
    .brand-name { font: 800 17px Manrope,sans-serif; color:#f5f6ff; }
    .brand-sub { color:#93a1c1; font-size:11px; margin-top:2px; letter-spacing:.08em; text-transform:uppercase; }
    .eyebrow {
        color: #a99aff; text-transform:uppercase; letter-spacing:.17em;
        font-size:11px; font-weight:700; margin-bottom:10px;
    }
    .hero {
        position:relative; overflow:hidden; border:1px solid rgba(173,159,255,.22);
        border-radius:26px; padding:36px 40px; margin-bottom:24px;
        background: linear-gradient(115deg, rgba(37,35,79,.96), rgba(20,42,67,.94) 62%, rgba(17,65,77,.88));
        box-shadow: 0 18px 55px rgba(0,0,0,.22);
    }
    .hero:after {
        content:""; position:absolute; width:300px; height:300px; border-radius:50%;
        right:-75px; top:-155px; border:1px solid rgba(255,255,255,.13);
        box-shadow: 0 0 0 28px rgba(255,255,255,.025), 0 0 0 58px rgba(255,255,255,.02);
    }
    .hero h1 { font-size: clamp(30px,4vw,46px) !important; line-height:1.12; margin:0 0 12px 0; }
    .hero p { color:#c4cce4; font-size:15px; max-width:650px; margin:0; }
    .hero-tag {
        display:inline-block; border:1px solid rgba(255,255,255,.2); color:#d8d2ff;
        background:rgba(255,255,255,.07); border-radius:999px; padding:6px 11px;
        font-size:11px; margin-bottom:18px; letter-spacing:.06em;
    }
    .metric-card {
        background:linear-gradient(145deg,rgba(23,32,55,.96),rgba(16,23,41,.96));
        border:1px solid var(--line); border-radius:18px; padding:17px 19px;
        min-height:102px;
    }
    .metric-label { color:#9eabc7; font-size:12px; margin-bottom:8px; }
    .metric-value { color:#f4f5ff; font:800 25px Manrope,sans-serif; }
    .metric-note { color:#7f8dab; font-size:11px; margin-top:3px; }
    .section-head { font:700 20px Manrope,sans-serif; color:#f0f2ff; margin: 25px 0 5px; }
    .section-sub { color:#9ba8c4; font-size:13px; margin-bottom:15px; }
    .talk-card {
        background:linear-gradient(145deg,rgba(22,31,54,.98),rgba(15,22,39,.98));
        border:1px solid var(--line); border-radius:18px; padding:19px 20px;
        margin: 0 0 13px 0;
    }
    .talk-rank { color:#a99aff; font:700 11px Manrope,sans-serif; letter-spacing:.12em; text-transform:uppercase; }
    .talk-title { color:#f1f3ff; font:700 17px Manrope,sans-serif; margin:7px 0 6px; line-height:1.35; }
    .talk-meta { color:#a6b2ce; font-size:12px; margin-bottom:10px; }
    .talk-desc { color:#c0c9df; font-size:13px; line-height:1.55; }
    .topic-pill {
        display:inline-block; background:rgba(155,140,255,.12); border:1px solid rgba(155,140,255,.2);
        color:#c7bcff; padding:4px 9px; border-radius:999px; font-size:10px; margin:3px 4px 0 0;
    }
    .score-number { color:#72dce7; font:800 22px Manrope,sans-serif; text-align:right; }
    .score-caption { color:#91a0bd; font-size:10px; text-align:right; text-transform:uppercase; letter-spacing:.1em; }
    .seed-card {
        background:linear-gradient(120deg,rgba(79,67,146,.23),rgba(29,94,112,.15));
        border:1px solid rgba(161,145,255,.28); border-radius:18px; padding:20px 22px;
        margin: 10px 0 22px;
    }
    .seed-label { color:#b5aaff; font-size:10px; letter-spacing:.15em; text-transform:uppercase; font-weight:700; }
    .seed-title { color:#fff; font:700 19px Manrope,sans-serif; margin:7px 0; }
    .stButton > button {
        border:0 !important; border-radius:12px !important; min-height:46px;
        background:linear-gradient(100deg,#8c78f5,#6579e9) !important;
        color:#fff !important; font-weight:700 !important;
        box-shadow:0 8px 22px rgba(105,99,226,.23);
    }
    .stButton > button:hover { filter:brightness(1.08); border:0 !important; }
    .stSelectbox > div > div, .stFileUploader section {
        background:#151e33 !important; border-color:var(--line) !important; border-radius:12px !important;
    }
    [data-testid="stMetric"] {
        background:transparent; border:0;
    }
    .footer { color:#74819e; font-size:11px; text-align:center; margin-top:34px; padding-top:18px; border-top:1px solid var(--line); }
    div[data-testid="stAlert"] { border-radius:14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Data and recommendation logic (same content-based approach)
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(path="data/ted_talks_cleaned.csv"):
    return pd.read_csv(path)

def normalize_columns(frame):
    frame = frame.copy()
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    if "title" not in frame.columns:
        raise ValueError("The dataset must contain a 'title' column.")

    optional_columns = [
        "description", "transcript", "topics", "tags", "speaker_1",
        "all_speakers", "url", "event",
    ]
    for col in optional_columns:
        if col not in frame.columns:
            frame[col] = ""
        frame[col] = frame[col].fillna("").astype(str)

    frame["title"] = frame["title"].fillna("").astype(str)
    return frame[frame["title"].str.strip().ne("")].reset_index(drop=True)

def text_for_method(frame, method):
    if method == "Transcript":
        return (frame["title"] + " " + frame["transcript"] + " " + frame["description"]).str.strip()
    if method == "Topics":
        return (frame["title"] + " " + frame["topics"] + " " + frame["tags"]).str.strip()
    return (
        frame["title"] + " " + frame["description"] + " " + frame["topics"]
        + " " + frame["tags"] + " " + frame["transcript"]
    ).str.strip()

@st.cache_resource(show_spinner=False)
def build_similarity(texts, method):
    vectorizer = TfidfVectorizer(
        stop_words="english", max_features=50000, ngram_range=(1, 2)
    )
    matrix = vectorizer.fit_transform(texts)
    return cosine_similarity(matrix)

def value_or_fallback(value, fallback):
    value = str(value).strip() if value is not None else ""
    return value if value and value.lower() != "nan" else fallback

def speaker(row):
    return value_or_fallback(row.get("speaker_1"), value_or_fallback(row.get("all_speakers"), "Speaker not listed"))

def topic_text(row):
    return value_or_fallback(row.get("topics"), value_or_fallback(row.get("tags"), "Topics not listed"))

def safe(value):
    return html.escape(str(value), quote=True)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">T</div>
          <div><div class="brand-name">TED Discovery</div>
          <div class="brand-sub">Ideas · People · Perspectives</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Recommendation settings")
    uploaded_file = st.file_uploader("Use your own TED Talks CSV", type=["csv"])
    method = st.selectbox(
        "Similarity approach",
        ["Combined Text", "Transcript", "Topics"],
        help="Choose which talk content is compared.",
    )
    top_n = st.slider("Recommendations to show", min_value=3, max_value=15, value=6)
    st.markdown("---")
    st.markdown("#### About this app")
    st.caption(
        "A content-based discovery tool. TF-IDF converts talk text into weighted "
        "features, and cosine similarity finds talks with related content."
    )
    st.markdown("---")
    st.caption("Milestone 4 · Streamlit prototype")

# ---------------------------------------------------------------------
# Load and prepare data
# ---------------------------------------------------------------------
try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        data_source = uploaded_file.name
    else:
        raw_df = load_data()
        data_source = "data/ted_talks_cleaned.csv"
    df = normalize_columns(raw_df)
except FileNotFoundError:
    st.error("Dataset not found. Place `ted_talks_cleaned.csv` in the `data` folder or upload a CSV in the sidebar.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()

if df.empty:
    st.warning("No valid talks were found. Check that the CSV contains non-empty titles.")
    st.stop()

# ---------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-tag">YOUR PERSONAL IDEA EXPLORER</div>
      <div class="eyebrow">Ideas worth spreading</div>
      <h1>Find your next<br>mind-opening idea.</h1>
      <p>Start with a talk you love. Discover other TED Talks connected by themes,
      language and the ideas behind them.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(3)
metrics = [
    ("TALKS AVAILABLE", f"{len(df):,}", "In the current dataset"),
    ("MATCHING METHOD", method, "Text-based similarity"),
    ("RESULTS PER SEARCH", str(top_n), "Adjustable in the sidebar"),
]
for col, (label, value, note) in zip(metric_cols, metrics):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{safe(label)}</div>'
            f'<div class="metric-value">{safe(value)}</div>'
            f'<div class="metric-note">{safe(note)}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-head">Explore talks</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Choose a starting talk and let the recommendation engine find related ideas.</div>',
    unsafe_allow_html=True,
)

talk_titles = df["title"].tolist()
selected_title = st.selectbox(
    "Search or select a TED Talk",
    talk_titles,
    index=0,
    key="selected_talk",
)
selected_index = talk_titles.index(selected_title)

search_col, hint_col = st.columns([1.1, 2.2], vertical_alignment="center")
with search_col:
    discover = st.button("Discover related talks", type="primary", use_container_width=True)
with hint_col:
    st.caption(f"Dataset: {data_source}  ·  Method: {method}")

if discover:
    with st.spinner("Finding talks connected to your selection..."):
        prepared_text = tuple(text_for_method(df, method).tolist())
        similarity_matrix = build_similarity(prepared_text, method)
        scores = similarity_matrix[selected_index].copy()
        scores[selected_index] = -1
        best_indices = np.argsort(scores)[::-1][:top_n]
        st.session_state["ted_recommendations"] = {
            "selected_index": selected_index,
            "method": method,
            "top_n": top_n,
            "indices": best_indices.tolist(),
            "scores": scores[best_indices].tolist(),
            "source": data_source,
        }

recommendations = st.session_state.get("ted_recommendations")
if recommendations:
    # Recompute when the selected method or source has changed, so old results
    # are never displayed as if they came from the current settings.
    is_current = (
        recommendations["method"] == method
        and recommendations["top_n"] == top_n
        and recommendations["source"] == data_source
        and recommendations["selected_index"] == selected_index
    )
    if is_current:
        seed = df.iloc[selected_index]
        st.markdown(
            f"""
            <div class="seed-card">
              <div class="seed-label">Your starting talk</div>
              <div class="seed-title">{safe(seed['title'])}</div>
              <div class="talk-meta">Speaker: {safe(speaker(seed))}</div>
              <div class="talk-desc">{safe(topic_text(seed))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="section-head">Recommended for you</div>'
            f'<div class="section-sub">Ranked by TF-IDF and cosine similarity using {safe(method)}.</div>',
            unsafe_allow_html=True,
        )

        for rank, (idx, score) in enumerate(
            zip(recommendations["indices"], recommendations["scores"]), start=1
        ):
            row = df.iloc[int(idx)]
            description = value_or_fallback(row.get("description"), "")
            topics_value = topic_text(row)
            url = value_or_fallback(row.get("url"), "")
            topic_pills = "".join(
                f'<span class="topic-pill">{safe(part.strip())}</span>'
                for part in topics_value.replace(";", ",").split(",")[:4]
                if part.strip()
            )
            if not topic_pills:
                topic_pills = '<span class="topic-pill">TED Talk</span>'
            description_html = (
                f'<div class="talk-desc">{safe(description[:420])}'
                f'{"…" if len(description) > 420 else ""}</div>'
                if description else ""
            )
            link_html = (
                f'<div style="margin-top:12px"><a href="{safe(url)}" target="_blank" '
                f'style="color:#8edee8;text-decoration:none;font-size:12px;font-weight:700;">'
                f'Open talk ↗</a></div>'
                if url.startswith("http") else ""
            )
            left, right = st.columns([5, 1])
            with left:
                st.markdown(
                    f"""
                    <div class="talk-card">
                      <div class="talk-rank">MATCH {rank:02d}</div>
                      <div class="talk-title">{safe(row['title'])}</div>
                      <div class="talk-meta">Speaker: {safe(speaker(row))}</div>
                      <div>{topic_pills}</div>
                      {description_html}
                      {link_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown(
                    f'<div style="padding:24px 4px 0">'
                    f'<div class="score-number">{float(score):.3f}</div>'
                    f'<div class="score-caption">Similarity</div></div>',
                    unsafe_allow_html=True,
                )
                st.progress(max(0.0, min(1.0, float(score))))
    else:
        st.info("Your selection or settings have changed. Click **Discover related talks** to refresh the recommendations.")
else:
    st.markdown(
        """
        <div class="talk-card" style="text-align:center;padding:30px 20px;">
          <div class="eyebrow">Ready when you are</div>
          <div class="talk-title">Your next great idea is one search away.</div>
          <div class="talk-desc">Select a talk above, then choose <b>Discover related talks</b>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("How the recommendation system works"):
    st.markdown(
        """
        This application uses **content-based filtering**. It compares the text of TED Talks
        and recommends talks with similar content.

        - **Combined Text:** title, description, topics, tags and transcript.
        - **Transcript:** title, transcript and description.
        - **Topics:** title, topics and tags.
        - **TF-IDF:** converts text into weighted numerical features.
        - **Cosine similarity:** compares the feature vectors and ranks related talks.

        The recommendation engine is unchanged in principle; this redesign updates the
        Streamlit presentation and interaction flow. It does not use user-history or
        collaborative filtering.
        """
    )

st.markdown(
    '<div class="footer">TED DISCOVERY · CONTENT-BASED RECOMMENDATION SYSTEM · MILESTONE 4</div>',
    unsafe_allow_html=True,
)
