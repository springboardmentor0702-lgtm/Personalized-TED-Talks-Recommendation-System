import streamlit as st

import components as C
import config
import flows
import recommend as R
import session

C.page_open("discover", "Discover", "What are you<br><em>curious</em> about?",
            "Start from talks you have loved, topics you follow, or simply a phrase. Use any one, or combine them: "
            "we blend the signals into one ranked list.")
with st.spinner("Loading the talk catalogue and models"):
    store = C.get_store_or_stop()
df = store.df

spec: R.QuerySpec = st.session_state.get("spec") or R.QuerySpec()
if st.session_state.get("ctx", {}).get("kind") == "similar":
    spec = R.QuerySpec()      # a More Like This detour must not leak its single talk into the next search
POP = store.topic_counts.index[:14].tolist()
seed = {"d_liked": list(spec.liked_ids), "d_topics": list(spec.tags), "d_more": [t for t in spec.tags if t not in POP], "d_text": spec.text, "d_k": min(max(spec.k, 3), 20),
        "d_approach": spec.approach, "d_w": spec.text_weight}
for k_, v_ in seed.items():
    st.session_state.setdefault(k_, v_)

ids = df["talk_id"].tolist()
labels = dict(zip(df["talk_id"], df["title"] + " by " + df["speaker_1"]))


def _toggle(tag: str) -> None:
    cur = list(st.session_state.get("d_topics") or [])
    st.session_state["d_topics"] = [t for t in cur if t != tag] if tag in cur else cur + [tag]


def _use_saved(saved: list) -> None:
    """User-profile input: start from the talks saved in the visitor's account (max five, most recent first)."""
    st.session_state["d_liked"] = [i for i in saved if i in labels][:5]


def _example(phrase: str) -> None:
    st.session_state["d_text"] = phrase


with st.container(key="discover_form"):
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.html('<div class="step-num">01</div><h2 class="panel-title">Talks you have liked</h2>'
                '<p class="panel-note">Type a title or a speaker’s name. Pick up to five; we look for talks that sound like them.</p>')
        _saved = session.saved_ids()
        if session.current_user() is None:
            st.caption("Have an account? Log in to start from the talks you saved.")
        elif _saved:
            st.button(f"Use my saved talks ({min(len(_saved), 5)} of {len(_saved)})", key="use_saved", on_click=_use_saved, args=(list(_saved),),
                      help="Fills the liked talks with your most recently saved ones")
        else:
            st.caption("Use Save talk on any card and your saved talks appear here as a starting point.")
        st.multiselect("Liked talks", ids, key="d_liked", format_func=lambda i: labels[i], max_selections=5,
                       placeholder=f"Search {len(df):,} talks by title or speaker", label_visibility="collapsed")
        st.html('<div class="step-num" style="margin-top:1.6rem">02</div><h2 class="panel-title">Topics that pull you in</h2>'
                '<p class="panel-note">Tap a topic to switch it on or off. Selected topics show a tick.</p>')
        chosen = list(st.session_state.get("d_topics") or [])
        with st.container(key="topic_grid", horizontal=True):
            for t in POP:
                on = t in chosen
                st.button(("✓ " if on else "") + t, key=f"tp_{t}", type="primary" if on else "secondary",
                          on_click=_toggle, args=(t,), help=("Remove " if on else "Add ") + t)
        more = [t for t in store.topics if t not in POP]
        extra = st.multiselect("Search all 457 topics", more, key="d_more",
                               placeholder="Search all topics")
        # topics picked from the search box join the toggled ones
        merged = [t for t in chosen if t in POP] + list(extra)
        st.session_state["d_topics"] = merged
    with right:
        st.html('<div class="step-num">03</div><h2 class="panel-title">Or just say it</h2>'
                '<p class="panel-note">A phrase or a question in your own words. It is matched against what speakers actually said.</p>')
        st.text_input("Concept", key="d_text", placeholder="e.g. why loneliness changes our health", label_visibility="collapsed", max_chars=200)
        with st.container(key="phrase_grid", horizontal=True):
            for ph in ("how sleep affects memory", "the future of cities", "creativity in schools", "why we feel lonely"):
                st.button(ph, key=f"ph_{ph}", on_click=_example, args=(ph,))
        st.html('<div class="step-num" style="margin-top:1.6rem">04</div><h2 class="panel-title">How many talks?</h2>')
        st.slider("How many talks would you like us to find?", 3, 20, key="d_k", format="%d talks")
        with st.expander("Advanced settings"):
            st.selectbox("How should we compare talks?", list(config.APPROACHES), key="d_approach",
                         format_func=lambda a: config.APPROACH_LABELS[a],
                         help="Applies when you have picked liked talks. The first option scored best in our offline test.")
            st.slider("How much a phrase leans on what speakers said", 0.0, 1.0, key="d_w", step=0.05,
                      help="Phrase search mixes spoken words with topic tags. 0.70 means 70% spoken words, the default.")
            st.caption("We do not use other viewers’ behaviour to recommend talks: this dataset has none, and we did not invent any.")

tags = list(st.session_state.get("d_topics") or [])
new = R.QuerySpec(liked_ids=list(st.session_state["d_liked"]), tags=tags, text=(st.session_state["d_text"] or "").strip(),
                  k=int(st.session_state["d_k"]), approach=st.session_state["d_approach"], text_weight=float(st.session_state["d_w"]))
sig = new.signals()
bits = ([f"{len(new.liked_ids)} liked talk{'s' if len(new.liked_ids) != 1 else ''}"] if new.liked_ids else []) \
    + ([f"{len(tags)} topic{'s' if len(tags) != 1 else ''}"] if tags else []) + (["1 phrase"] if new.text else [])
st.html(f'<div class="summary-line">{" · ".join(bits) if bits else "Nothing selected yet"} · {new.k} talks</div>')

if st.button("Surprise me", key="surprise", help="Start from a random talk and see what is closest to it"):
    flows.surprise()
    st.switch_page(C.PAGE_OBJS["recommendations"])
if st.button("Show my recommendations", type="primary", key="go"):
    if not sig:
        st.warning("Add at least one liked talk, topic or phrase first.")
    else:
        with st.spinner("Ranking all talks"):
            flows.new_query(new)
        st.switch_page(C.PAGE_OBJS["recommendations"])
C.vband("discover", "One question leads to <em>the next.</em>", "Change a topic, add a phrase, ask again.")
C.footer()
