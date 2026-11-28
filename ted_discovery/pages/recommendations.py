import streamlit as st

import components as C
import config
import flows
import session

C.page_open("recommendations", "Recommendations", "Your next<br><em>ideas.</em>")
res = st.session_state.get("result")
store = C.get_store_or_stop()
C.scroll_top_if_requested()
ctx = st.session_state.get("ctx") or {"kind": "query"}
hist = st.session_state.get("history") or []

if st.session_state.pop("need_login", False):
    st.info("Log in or create an account to keep talks in your library. The talk you just chose will be saved as soon as you do.")
    with C.hcontainer("login_hint"):
        st.page_link(C.PAGE_OBJS["login"], label="Log in or create an account")

if res is None or res.table.empty:
    notes = "".join(f"<p>{C.esc(n)}</p>" for n in (res.notes if res else [])) or \
        "<p>Pick a few talks, topics or a phrase and your ranked list will appear here.</p>"
    st.html(f'<div class="empty"><div class="h2">Start with <em>one</em> idea</div>{notes}</div>')
    with C.hcontainer("empty_actions"):
        st.page_link(C.PAGE_OBJS["discover"], label="Go to Discover")
        if st.button("Surprise me", key="empty_surprise"):
            flows.surprise()
            st.rerun()
else:
    spec, t = res.spec, res.table
    if hist:
        st.button("← Back to previous results", key="back", on_click=flows.go_back)
    if ctx["kind"] == "similar":
        src = store.df.iloc[store.id_to_idx[ctx["source"]]]
        st.html(f'<div class="source-card"><div class="label">{"Surprise pick: more like this talk" if ctx.get("surprise") else "More like this talk"}</div><h2 class="source-title">{C.esc(src["title"])}</h2>'
                f'<div class="row-speaker">{C.esc(src["speaker_1"])}</div>{C.chips(src["tag_list"], limit=5)}'
                f'<p class="legend-note">This talk is left out of the list below. Ranked by '
                f'{C.esc(config.APPROACH_LABELS[config.DEFAULT_APPROACH].split(" (")[0].lower())}.</p></div>')
    else:
        parts = []
        if spec.liked_ids:
            ts = [store.df.iloc[store.id_to_idx[i]]["title"] for i in spec.liked_ids]
            parts.append("Because you liked <b>" + "</b>, <b>".join(C.esc(x) for x in ts[:3]) + (f" and {len(ts)-3} more" if len(ts) > 3 else "") + "</b>")
        if spec.tags:
            parts.append("topics: <b>" + ", ".join(C.esc(x) for x in spec.tags[:5]) + "</b>")
        if spec.text:
            parts.append(f"phrase: <b>“{C.esc(spec.text)}”</b>")
        st.html(f'<p class="lede" style="margin-top:0;margin-bottom:1.6rem">{"; ".join(parts)}.</p>')
    for n in res.notes:
        st.info(n)
    cap = {"talks": f"{spec.approach.replace('_', ' ')} similarity", "topics": "topic similarity", "text": "phrase similarity"}
    caption = "blended score" if len(res.signals) > 1 else cap[res.signals[0]]
    top = t.iloc[0]
    st.html(C.feature_card(top, caption))
    C.talk_actions(int(top["talk_id"]), "r", flows.more_like)
    if len(t) > 1:
        st.html('<div class="rule"></div><div class="label" style="margin-bottom:.4rem">The rest of the shortlist</div>')
        mx = float(top["score"])
        for _, r in t.iloc[1:].iterrows():
            st.html(C.row_card(r, mx))
            C.talk_actions(int(r["talk_id"]), "r", flows.more_like)
    st.html(f'<p class="legend-note">Showing {len(t)} talks. Scores are cosine similarities between 0 and 1 (higher is closer). Highlighted words are the transcript terms that contributed most to each score. They rank talks against each other; they are not probabilities or ratings.</p>')
    can_more = spec.k < flows.MAX_K and len(t) >= spec.k
    st.button("Show more talks", key="more", on_click=flows.show_more, disabled=not can_more,
              help=None if can_more else "That is the most we show for one search")
    C.vband("recommendations", "Every result is <em>explained.</em>", "Each card says why it was chosen: shared topics and the similarity score.")
    st.page_link(C.PAGE_OBJS["discover"], label="Adjust my inputs")
C.footer()
