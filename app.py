
import streamlit as st
import pandas as pd
import numpy as np
import ast
import html
import re

from pathlib import Path
from urllib.parse import urlparse
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TED Talks | Discover Ideas",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS - EXISTING LIGHT COLOUR THEME
# =====================================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background: #F7F6F2 !important;
    color: #292824 !important;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1700px;
    width: 96%;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Streamlit header - keep sidebar controls accessible */

header[data-testid="stHeader"] {
    display: block !important;
    background: #F7F6F2 !important;
    box-shadow: none !important;
}

/* Hide Deploy button without hiding sidebar controls */

[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Keep sidebar collapse and expand controls visible */

button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] button {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    color: #292824 !important;
}

/* Hide Streamlit menu and footer */

#MainMenu {
    visibility: hidden !important;
}

footer {
    visibility: hidden !important;
}
/* =========================================
   SIDEBAR - BALANCED SPACING
========================================= */

section[data-testid="stSidebar"] {
    background: #EEEAE2 !important;
    border-right: 1px solid #E2DCD2;
}

/* Sidebar padding */

section[data-testid="stSidebar"] > div {
    padding: 1.25rem 1.1rem !important;
}

/* Medium spacing between elements */

section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.85rem !important;
}

/* Branding */

.sidebar-brand {
    font-size: 27px;
    font-weight: 850;
    color: #292824;
    letter-spacing: -1px;
    margin-bottom: 3px;
}

.sidebar-brand span {
    color: #C46D50;
}

.sidebar-tagline {
    color: #77736D;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 2px;
    margin-bottom: 12px;
}

/* Section headings */

.sidebar-heading {
    color: #A75B42;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.1px;
    margin-top: 8px;
    margin-bottom: 6px;
}

/* Sidebar text */

section[data-testid="stSidebar"] p {
    color: #393630 !important;
    font-size: 13px;
    line-height: 1.6;
    margin-bottom: 5px !important;
}

/* Labels */

section[data-testid="stSidebar"] label {
    margin-bottom: 4px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

/* Dropdowns */

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    min-height: 42px !important;
    border-radius: 8px !important;
}

/* Dividers */

section[data-testid="stSidebar"] hr {
    margin-top: 12px !important;
    margin-bottom: 12px !important;
    border-color: #DDD5C9 !important;
}

/* About section */

.sidebar-about {
    color: #77736D;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 4px;
}

/* Main navigation */

.nav-brand {
    font-size: 25px;
    font-weight: 850;
    color: #292824;
    letter-spacing: -1px;
}

.nav-brand span {
    color: #C46D50;
}

.nav-tag {
    color: #77736D;
    font-size: 13px;
    text-align: right;
    padding-top: 9px;
}

/* Hero section - compact boxed design */

.hero {
    background: #EEEAE2 !important;
    border: 1px solid #E5DFD4 !important;
    border-radius: 15px !important;
    padding: 24px 32px !important;
    margin: 22px 0 26px !important;
}

.hero-eyebrow {
    color: #A75B42;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    margin-bottom: 10px;
}

.hero h1 {
    color: #292824 !important;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0 0 9px;
}

.hero p {
    color: #69645D !important;
    font-size: 13px;
    line-height: 1.6;
    margin: 0;
    max-width: 850px;
}

/* Section headings */

.section-title {
    color: #292824;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #77736D;
    font-size: 13px;
    margin-bottom: 18px;
}

/* Labels */

.stApp label,
.stApp [data-testid="stWidgetLabel"] p {
    color: #393630 !important;
    font-weight: 600 !important;
}

/* Search field and dropdowns */

.stApp div[data-baseweb="select"] > div,
.stApp div[data-baseweb="input"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D5CBBE !important;
    border-radius: 9px !important;
    box-shadow: 0 1px 3px rgba(41, 40, 36, 0.04) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

/* Search field hover */

.stApp div[data-baseweb="select"] > div:hover,
.stApp div[data-baseweb="input"] > div:hover {
    border-color: #BDAE9D !important;
}

/* Search field focus */

.stApp div[data-baseweb="select"] > div:focus-within,
.stApp div[data-baseweb="input"] > div:focus-within {
    border: 1px solid #C46D50 !important;
    box-shadow: 0 0 0 2px rgba(196, 109, 80, 0.12) !important;
}

/* Input text */

.stApp div[data-baseweb="select"] input,
.stApp div[data-baseweb="input"] input {
    color: #292824 !important;
    -webkit-text-fill-color: #292824 !important;
}

.stApp input::placeholder {
    color: #969087 !important;
    -webkit-text-fill-color: #969087 !important;
}

/* Buttons */

.stButton > button {
    background: #C46D50 !important;
    color: #FFFFFF !important;
    border: 1px solid #C46D50 !important;
    border-radius: 9px !important;
    min-height: 44px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #A95A40 !important;
    border-color: #A95A40 !important;
    color: #FFFFFF !important;
}

/* Selected talk */

.selected-card {
    background: #FFFFFF;
    border: 1px solid #E2C9BC;
    border-left: 5px solid #C46D50;
    border-radius: 13px;
    padding: 25px 27px;
    margin: 14px 0 30px;
}

.selected-title {
    color: #292824;
    font-size: 24px;
    font-weight: 800;
    line-height: 1.4;
    margin-bottom: 8px;
}

/* Recommendation cards */

.talk-card {
    background: #FFFFFF;
    border: 1px solid #E8E3DA;
    border-radius: 13px;
    padding: 23px;
    margin-bottom: 18px;
    min-height: 290px;
    transition: .2s ease;
}

.talk-card:hover {
    border-color: #D5A18D;
    box-shadow: 0 5px 16px rgba(60,48,35,.07);
    transform: translateY(-2px);
}

.talk-number {
    color: #C46D50;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 10px;
}

.talk-title {
    color: #292824;
    font-size: 19px;
    font-weight: 750;
    line-height: 1.45;
    margin-bottom: 8px;
}

.talk-speaker {
    color: #77736D;
    font-size: 13px;
    margin-bottom: 13px;
}

.talk-description {
    color: #5E5A53;
    font-size: 13px;
    line-height: 1.8;
    margin-top: 13px;
}

/* Topic chips */

.topic-chip {
    display: inline-block;
    background: #F3EDE7;
    color: #A75B42;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 11px;
    margin: 3px 4px 3px 0;
}

/* Similarity */

.score-label {
    color: #77736D;
    font-size: 12px;
    font-weight: 600;
    margin-top: 13px;
}

/* TED links */

.watch-link {
    display: inline-block;
    color: #A75B42 !important;
    font-size: 13px;
    font-weight: 700;
    text-decoration: none;
    margin-top: 12px;
}

.watch-link:hover {
    color: #81432F !important;
    text-decoration: underline;
}

/* Footer */

.footer {
    text-align: center;
    color: #969087;
    font-size: 12px;
    padding-top: 35px;
    padding-bottom: 15px;
}

/* Dividers */

hr {
    border-color: #E7E1D8 !important;
}

/* Responsive layout */

@media (max-width: 700px) {
    .block-container {
        width: 94%;
        padding-top: 1.2rem;
    }

    .hero {
        padding: 27px 23px;
    }

    .hero h1 {
        font-size: 29px;
    }

    .talk-card {
        min-height: auto;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL ARTIFACTS
# =====================================================

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model_artifacts"


@st.cache_resource
def load_model():

    matrix = load_npz(
        MODEL_DIR / "tfidf_matrix.npz"
    )

    data = pd.read_csv(
        MODEL_DIR / "talk_metadata.csv"
    )

    data["title"] = data["title"].fillna("")
    data["speaker_1"] = data["speaker_1"].fillna(
        "Unknown Speaker"
    )
    data["topics"] = data["topics"].fillna("")
    data["description"] = data["description"].fillna(
        "Description not available."
    )
    data["url"] = data["url"].fillna("")

    if matrix.shape[0] != len(data):
        raise ValueError(
            "Model and metadata row counts do not match."
        )

    return matrix, data


try:

    tfidf_matrix, metadata = load_model()

except Exception as error:

    st.error(f"Unable to load model: {error}")
    st.stop()


# =====================================================
# 4. TOPIC PARSING
# =====================================================

def parse_topics(value):

    if not isinstance(value, str) or not value.strip():
        return []

    try:

        parsed = ast.literal_eval(value)

        if isinstance(parsed, (list, tuple, set)):

            return [
                str(topic).strip()
                for topic in parsed
                if str(topic).strip()
            ]

    except (ValueError, SyntaxError):
        pass

    return [
        topic.strip()
        for topic in value.split(",")
        if topic.strip()
    ]


# =====================================================
# 5. RECOMMENDATION ENGINE
# =====================================================

def recommend_talks(talk_title, top_n=5):

    matches = metadata.index[
        metadata["title"].str.casefold()
        == talk_title.strip().casefold()
    ].tolist()

    if not matches:
        return pd.DataFrame()

    talk_index = matches[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[talk_index],
        tfidf_matrix
    ).ravel()

    similarity_scores[talk_index] = -1

    top_indices = np.argsort(
        similarity_scores
    )[::-1][:top_n]

    results = metadata.iloc[top_indices].copy()

    results["similarity_score"] = (
        similarity_scores[top_indices]
    )

    results["topic_list"] = (
        results["topics"].apply(parse_topics)
    )

    return results.reset_index(drop=True)


# =====================================================
# 6. DISPLAY FORMATTING HELPERS
# =====================================================

def title_case_text(value):

    if not isinstance(value, str):
        return ""

    value = " ".join(value.split())

    if not value:
        return value

    small_words = {
        "a", "an", "and", "as", "at", "but", "by",
        "for", "from", "in", "into", "of", "on",
        "or", "the", "to", "with", "vs"
    }

    acronyms = {
        "ai": "AI",
        "ted": "TED",
        "3d": "3D",
        "4d": "4D",
        "5g": "5G",
        "usa": "USA",
        "uk": "UK",
        "nasa": "NASA",
        "ceo": "CEO",
        "it": "IT",
        "usa": "USA"
    }

    words = list(re.finditer(r"\b[\w']+\b", value))
    replacements = []

    for i, match in enumerate(words):

        word = match.group(0)
        key = word.casefold()

        if key in acronyms:
            replacement = acronyms[key]

        elif i > 0 and i < len(words) - 1 and key in small_words:
            replacement = key

        else:
            replacement = word[:1].upper() + word[1:].lower()

        replacements.append(
            (match.start(), match.end(), replacement)
        )

    for begin, finish, replacement in reversed(replacements):

        value = (
            value[:begin]
            + replacement
            + value[finish:]
        )

    return value


def sentence_case_text(value):

    if not isinstance(value, str):
        return ""

    value = " ".join(value.split())

    if not value:
        return value

    value = value[0].upper() + value[1:]

    value = re.sub(
        r'([.!?]\s+)([a-z])',
        lambda m: m.group(1) + m.group(2).upper(),
        value
    )

    # Restore known speaker names in descriptions
    for speaker in metadata["speaker_1"].dropna().unique():

        speaker = str(speaker).strip()

        if len(speaker) > 2:

            pattern = re.compile(
                re.escape(speaker),
                re.IGNORECASE
            )

            value = pattern.sub(
                lambda match: speaker,
                value
            )

    # Common acronyms
    for word in ["ted", "ceo", "usa", "nasa", "ai", "uk"]:

        value = re.sub(
            rf"\b{word}\b",
            word.upper(),
            value,
            flags=re.IGNORECASE
        )

    return value


def safe_ted_link(value):

    url = str(value).strip()
    parsed = urlparse(url)

    if parsed.scheme in ("http", "https") and parsed.netloc:

        return (
            f'<a class="watch-link" '
            f'href="{html.escape(url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">'
            f'▶ Watch TED Talk ↗</a>'
        )

    return (
        '<span class="score-label">'
        'TED Talk URL unavailable</span>'
    )

def reset_topic_filter():
    st.session_state["sidebar_topic_filter"] = []
# =====================================================
# 7. SIDEBAR
# =====================================================

st.sidebar.markdown(
    '<div class="sidebar-brand">TED<span>Talks.</span></div>'
    '<div class="sidebar-tagline">'
    'Discover ideas. Explore perspectives.'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown(
    '<div class="sidebar-heading">EXPLORE & FILTER</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("**Recommendation Settings**")

top_n = st.sidebar.selectbox(
    "Number of recommendations",
    [5, 10],
    index=0,
    key="sidebar_top_n"
)

sort_order = st.sidebar.selectbox(
    "Sort recommendations",
    ["Highest Similarity", "Lowest Similarity"],
    index=0,
    key="sidebar_sort"
)

# Get recommendations from session state
current_recommendations = st.session_state.get(
    "recommendations",
    pd.DataFrame()
)

# Topic options are populated after recommendations are generated
available_topics = []

if (
    isinstance(current_recommendations, pd.DataFrame)
    and not current_recommendations.empty
    and "topic_list" in current_recommendations.columns
):

    available_topics = sorted(
        {
            topic
            for topics in current_recommendations["topic_list"]
            for topic in topics
        },
        key=str.casefold
    )

topic_label_map = {
    title_case_text(topic): topic
    for topic in available_topics
}

topic_labels = list(topic_label_map.keys())

st.sidebar.markdown("**Filter by Topic**")

selected_topic_labels = st.sidebar.multiselect(
    "Choose topics",
    options=topic_labels,
    placeholder="All topics",
    key="sidebar_topic_filter"
)

selected_raw_topics = {
    topic_label_map[label]
    for label in selected_topic_labels
}

st.sidebar.divider()

st.sidebar.markdown(
    '<div class="sidebar-heading">ABOUT THIS PROJECT</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="sidebar-about">'
    'Discover similar TED Talks using machine learning '
    'and content similarity.'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.caption(
    "Personalized TED Talks Recommendation System"
)


# =====================================================
# 8. MAIN NAVIGATION HEADER
# =====================================================

nav1, nav2 = st.columns([3, 1])

with nav1:

    st.markdown(
        '<div class="nav-brand">TED<span>Talks.</span></div>',
        unsafe_allow_html=True
    )

with nav2:

    st.markdown(
        '<div class="nav-tag">Discover · Explore · Learn</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 9. HERO SECTION
# =====================================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-eyebrow">PERSONALIZED TED TALK DISCOVERY</div>'
    '<h1>Ideas worth discovering.</h1>'
    '<p>Explore inspiring TED Talks and discover new ideas. '
    'Select a talk you enjoy and let our machine learning '
    'recommendation engine find similar talks for you.</p>'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 10. SEARCH SECTION
# =====================================================

st.markdown(
    '<div class="section-title">Find Your Next TED Talk</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Search and select a talk to discover recommendations '
    'based on its content.'
    '</div>',
    unsafe_allow_html=True
)

all_titles = sorted(
    metadata.loc[
        metadata["title"].str.strip() != "",
        "title"
    ].unique().tolist(),
    key=str.casefold
)

selected_talk = st.selectbox(
    "Search TED Talks by title",
    options=all_titles,
    index=None,
    placeholder="Start typing a TED Talk title...",
    format_func=title_case_text,
    key="main_talk_search"
)

left_col, button_col, right_col = st.columns([1, 2, 1])

with button_col:
    generate = st.button(
        "Find Similar Talks",
        use_container_width=True,
        type="primary",
        disabled=selected_talk is None,
        on_click=reset_topic_filter
    )

if generate:

    with st.spinner("Finding similar TED Talks..."):

        recommendations = recommend_talks(
            selected_talk,
            top_n
        )

    st.session_state["recommendations"] = recommendations
    st.session_state["selected_talk"] = selected_talk

    


# =====================================================
# 11. SELECTED TALK AND RECOMMENDATIONS
# =====================================================

if (
    selected_talk is not None
    and st.session_state.get("selected_talk") == selected_talk
):

    selected_rows = metadata.loc[
        metadata["title"].str.casefold()
        == selected_talk.strip().casefold()
    ]

    if not selected_rows.empty:

        selected_row = selected_rows.iloc[0]

        selected_topics = parse_topics(
            selected_row["topics"]
        )

        selected_topics_html = "".join(
            f'<span class="topic-chip">'
            f'{html.escape(title_case_text(topic))}</span>'
            for topic in selected_topics[:10]
        )

        selected_description = html.escape(
            sentence_case_text(
                str(selected_row["description"])
            )
        )

        if len(selected_description) > 650:

            selected_description = (
                selected_description[:647].rsplit(" ", 1)[0]
                + "..."
            )

        selected_card = (
            '<div class="selected-card">'
            '<div class="talk-number">YOUR SELECTED TED TALK</div>'

            f'<div class="selected-title">'
            f'{html.escape(title_case_text(str(selected_row["title"])))}</div>'

            f'<div class="talk-speaker">'
            f'Presented by '
            f'{html.escape(title_case_text(str(selected_row["speaker_1"])))}</div>'

            f'<div>{selected_topics_html}</div>'

            f'<div class="talk-description">'
            f'{selected_description}</div>'

            f'{safe_ted_link(selected_row["url"])}'

            '</div>'
        )

        st.markdown(
            selected_card,
            unsafe_allow_html=True
        )

    # -----------------------------------------------
    # RECOMMENDATIONS
    # -----------------------------------------------

    recommendations = st.session_state[
        "recommendations"
    ].copy()

    st.divider()

    st.markdown(
        '<div class="section-title">Recommended For You</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Discover talks selected based on content similarity.'
        '</div>',
        unsafe_allow_html=True
    )

    # Apply topic filtering from sidebar

    if selected_raw_topics:

        recommendations = recommendations[
            recommendations["topic_list"].apply(
                lambda topics: bool(
                    set(topics).intersection(selected_raw_topics)
                )
            )
        ]

    # Apply sorting from sidebar

    recommendations = recommendations.sort_values(
        by="similarity_score",
        ascending=(sort_order == "Lowest Similarity")
    ).reset_index(drop=True)

    # Display recommendation cards

    if recommendations.empty:

        st.info(
            "No recommendations match the selected topics. "
            "Try clearing the topic filter."
        )

    else:

        st.caption(
            f"Showing {len(recommendations)} recommended TED Talks"
        )

        for start in range(0, len(recommendations), 2):

            card_columns = st.columns(2, gap="large")

            for offset, column in enumerate(card_columns):

                row_index = start + offset

                if row_index >= len(recommendations):
                    continue

                row = recommendations.iloc[row_index]

                title = html.escape(
                    title_case_text(str(row["title"]))
                )

                speaker = html.escape(
                    title_case_text(str(row["speaker_1"]))
                )

                description_text = sentence_case_text(
                    str(row["description"])
                )

                description = html.escape(
                    description_text
                )

                if len(description) > 520:

                    description = (
                        description[:517].rsplit(" ", 1)[0]
                        + "..."
                    )

                topics_html = "".join(
                    f'<span class="topic-chip">'
                    f'{html.escape(title_case_text(str(topic)))}</span>'
                    for topic in row["topic_list"][:8]
                )

                score = float(
                    row["similarity_score"]
                )

                score_percentage = max(
                    0,
                    min(100, score * 100)
                )

                card_html = (
                    '<div class="talk-card">'

                    f'<div class="talk-number">'
                    f'RECOMMENDATION {row_index + 1:02d}</div>'

                    f'<div class="talk-title">{title}</div>'

                    f'<div class="talk-speaker">'
                    f'Presented by {speaker}</div>'

                    f'<div>{topics_html}</div>'

                    f'<div class="talk-description">'
                    f'{description}</div>'

                    f'<div class="score-label">'
                    f'Similarity Score: {score:.4f}</div>'

                    '<div style="background:#EAE7E0;'
                    'height:6px;border-radius:10px;'
                    'margin-top:7px;overflow:hidden;">'

                    f'<div style="width:{score_percentage:.2f}%;'
                    'background:#C46D50;height:6px;'
                    'border-radius:10px;"></div>'

                    '</div>'

                    f'{safe_ted_link(row["url"])}'

                    '</div>'
                )

                with column:

                    st.markdown(
                        card_html,
                        unsafe_allow_html=True
                    )


# =====================================================
# 12. EMPTY STATE
# =====================================================

elif selected_talk is None:

    st.markdown(
        '<div style="background:#EEEAE2;'
        'border:1px solid #E5DFD4;'
        'border-radius:12px;padding:22px;'
        'margin-top:25px;">'
        '<div style="font-size:16px;font-weight:700;'
        'color:#292824;">Your next idea starts here.</div>'
        '<div style="font-size:13px;color:#77736D;'
        'margin-top:7px;">'
        'Choose a TED Talk above to discover talks '
        'with similar ideas and topics.'
        '</div></div>',
        unsafe_allow_html=True
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown(
    '<div class="footer">'
    'TED Talks Recommendation System<br>'
    'Powered by TF-IDF Vectorization and Cosine Similarity'
    '</div>',
    unsafe_allow_html=True
)
