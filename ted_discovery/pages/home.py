import streamlit as st

import components as C
import config
import data_access as da

try:
    n = da.talk_count()
except Exception:
    n = 0
C.inject_theme()
C.static_notice()

with st.container(key="hero"):
    st.html(C.stage("doorway", "dark", "stage-hero"))
    C.topbar()
    st.html(f"""<div class="hero-copy"><div class="eyebrow">{config.APP_NAME} · TED Talks discovery</div>
<h1 class="hero-title"><span>Follow</span><span>the <em>question.</em></span></h1>
<p class="hero-sub">{(f"{n:,} talks" if n else "Thousands of talks")}, read for what the speakers actually said. Tell us what you are curious about and we will show you where to step through.</p></div>""")
    with st.container(key="hero_actions", horizontal=True):
        st.page_link(C.PAGE_OBJS["library"], label="Explore Talks")
        with st.container(key="act_primary"):
            st.page_link(C.PAGE_OBJS["discover"], label="Discover My Next Idea")
    with st.container(key="hero_foot_row", horizontal=True):
        st.html('<span class="mono" style="font-size:.64rem;letter-spacing:.14em;text-transform:uppercase;color:rgba(var(--gr),.75)">TF-IDF over transcripts and topic tags</span>')
        with st.container(key="hero_foot_links", horizontal=True):
            for k, lbl in (("about", "About"), ("help", "Help"), ("privacy", "Privacy"), ("terms", "Terms")):
                st.page_link(C.PAGE_OBJS[k], label=lbl)
