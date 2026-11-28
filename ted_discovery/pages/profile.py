import streamlit as st

import auth
import components as C
import flows
import session

C.page_open("profile", "Your profile", "Your <em>saved</em> talks.")
u = session.current_user()
if not u:
    st.html('<div class="empty"><div class="h2">Log in to see <em>your</em> talks</div><p>Your saved talks and account settings live here.</p></div>')
    with C.hcontainer("login_hint"):
        st.page_link(C.PAGE_OBJS["login"], label="Log in or create an account")
    C.footer()
    st.stop()

store = C.get_store_or_stop()
ids = [i for i in session.saved_ids() if i in store.id_to_idx]
st.html(f'<div class="summary-line">{C.esc(u["name"])} · {C.esc(u["email"])} · {len(ids)} saved talk{"s" if len(ids) != 1 else ""}</div>')
if not ids:
    st.html('<div class="empty"><div class="h2">Nothing saved <em>yet</em></div><p>Use Save talk on any recommendation or in the Library.</p></div>')
    st.page_link(C.PAGE_OBJS["discover"], label="Find something to save")
for i in ids:
    r = store.df.iloc[store.id_to_idx[i]]
    st.html(f"""<article class="row-card saved"><div class="row-rank" aria-hidden="true"></div><div><h3 class="row-title">{C.esc(r['title'])}</h3>
<div class="row-speaker">{C.esc(r['speaker_1'])}</div>{C.chips(r['tag_list'], limit=4)}
<div class="meta"><span>{C._fmt_views(r['views'])} views</span><span>{r['duration_min']:.0f} min</span><span>{r['published_year']}</span></div>{C.ted_link(r['url'])}</div><div></div></article>""")
    C.talk_actions(i, "p", None)

st.html('<div class="rule"></div>')
with st.expander("Change password"):
    with st.form("pw_form"):
        old = st.text_input("Current password", type="password", key="pw_old")
        new = st.text_input("New password", type="password", key="pw_new")
        new2 = st.text_input("Confirm new password", type="password", key="pw_new2")
        go = st.form_submit_button("Change password")
    if go:
        err = auth.change_password(u["id"], old, new, new2)
        if err:
            st.error(err)
        else:
            session.logout()
            st.success("Password changed. All sessions were signed out. Please log in again.")
with st.expander("Delete account"):
    st.write("This permanently removes your account, your saved talks and your sessions.")
    with st.form("del_form"):
        dpw = st.text_input("Confirm with your password", type="password", key="del_pw")
        dgo = st.form_submit_button("Delete my account")
    if dgo:
        err = auth.delete_account(u["id"], dpw)
        if err:
            st.error(err)
        else:
            session.logout()
            st.switch_page(C.PAGE_OBJS["home"])
st.button("Log out", key="logout", on_click=session.logout)
C.vband("profile", "Your shelf of <em>ideas.</em>", "Saved talks stay with your account.")
C.footer()
