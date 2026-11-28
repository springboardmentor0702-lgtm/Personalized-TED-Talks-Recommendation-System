import streamlit as st

import components as C
import data_access as da
import flows
import session

PER = 12
C.page_open("library", "Library", "Every talk,<br><em>in one place.</em>",
            "Talks with their original descriptions, topics and TED links. Search, filter, then ask for more like any of them.")
store = C.get_store_or_stop()
df = store.df
if st.session_state.pop("need_login", False):
    st.info("Log in or create an account to save talks. The one you chose will be saved as soon as you do.")
    with C.hcontainer("login_hint"):
        st.page_link(C.PAGE_OBJS["login"], label="Log in or create an account")

c1, c2, c3 = st.columns([1.4, 1.4, 1], gap="medium")
q = c1.text_input("Search", placeholder="Title, speaker, event or description", key="lib_q")
tags = c2.multiselect("Topics (all must match)", store.topics, key="lib_tags", placeholder="Filter by topic")
sort = c3.selectbox("Sort by", ["Most viewed", "Newest", "Oldest", "Title A to Z", "Shortest"], key="lib_sort")
y0, y1 = int(df["published_year"].min()), int(df["published_year"].max())
only_saved = st.toggle("Show only my saved talks", key="lib_saved_only")
yr = st.slider("Published", y0, y1, (y0, y1), key="lib_years")

m = df
if q.strip():
    needle = q.strip().lower()
    hay = (m["title"] + " " + m["speaker_1"] + " " + m["event"] + " " + m["description"]).str.lower()
    m = m[hay.str.contains(needle, regex=False)]
for t in tags:
    m = m[m["tag_list"].map(lambda L, t=t: t in L)]
m = m[m["published_year"].between(*yr)]
if only_saved:
    m = m[m["talk_id"].astype(int).isin(session.saved_ids())]
m = {"Most viewed": m.sort_values("views", ascending=False), "Newest": m.sort_values(["published_year", "views"], ascending=[False, False]),
     "Oldest": m.sort_values(["published_year", "views"], ascending=[True, False]), "Title A to Z": m.sort_values("title"),
     "Shortest": m.sort_values("duration_min")}[sort]

sig = (q, tuple(tags), sort, yr, only_saved)
if st.session_state.get("lib_sig") != sig:
    st.session_state["lib_sig"], st.session_state["lib_page"] = sig, 0
pages = max(1, -(-len(m) // PER))
page = min(st.session_state.get("lib_page", 0), pages - 1)

st.html(f'<div class="summary-line">{len(m):,} talk{"s" if len(m) != 1 else ""} \u00b7 page {page + 1} of {pages}</div>')

if m.empty:
    st.html(f'<div class="empty"><div class="h2">No talks <em>match</em></div><p>{"You have not saved any talks that match yet. Use Save talk on any card." if only_saved else "Try fewer topics, a wider year range or a shorter search phrase."}</p></div>')
else:
    chunk = m.iloc[page * PER:(page + 1) * PER]
    rows = [chunk.iloc[i:i + 3] for i in range(0, len(chunk), 3)]
    for grp in rows:
        cols = st.columns(3, gap="medium")
        for col, (_, r) in zip(cols, grp.iterrows()):
            with col, st.container(key=f"card_{r['talk_id']}"):
                row = {"views": r["views"], "duration_min": r["duration_min"], "year": r["published_year"], "event": ""}
                st.html(f"""<article class="card">{C.chips(r['tag_list'], limit=3)}<h3 class="t">{C.esc(r['title'])}</h3>
<div class="s">{C.esc(r['speaker_1'])}</div><p class="d">{C.esc(r['description'])}</p>
<div class="meta"><span>{C._fmt_views(r['views'])} views</span><span>{r['duration_min']:.0f} min</span><span>{r['published_year']}</span></div>{C.ted_link(r['url'])}</article>""")
                saved = int(r["talk_id"]) in session.saved_ids()
                with C.hcontainer(f"lib_act_{r['talk_id']}"):
                    if st.button("More like this", key=f"lib_ml_{r['talk_id']}"):
                        flows.more_like(int(r["talk_id"]))
                        st.switch_page(C.PAGE_OBJS["recommendations"])
                    st.button("Saved \u2713" if saved else "Save talk", key=f"lib_sv_{r['talk_id']}", on_click=C._save_cb, args=(int(r["talk_id"]),))
    b1, b2, b3 = st.columns([1, 2, 1])
    if b1.button("Previous", disabled=page == 0, key="lib_prev"):
        st.session_state["lib_page"] = page - 1
        st.rerun()
    b2.html(f'<div class="pager">{page * PER + 1} to {min((page + 1) * PER, len(m))} of {len(m):,}</div>')
    if b3.button("Next", disabled=page >= pages - 1, key="lib_next"):
        st.session_state["lib_page"] = page + 1
        st.rerun()
C.vband("library", "Ideas are <em>connected.</em>", "Open any talk\u2019s neighbours with More like this.")
C.footer()
