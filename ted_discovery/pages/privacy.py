import streamlit as st

import components as C

C.page_open("privacy", "Privacy", "Your curiosity<br>stays <em>yours.</em>")
st.html("""<div class="prose">
<h3>What we collect</h3><p>You can browse without an account. If you sign up, CURIO stores your name, your email address, a salted password hash, your saved talks and your login sessions in a local database file on the machine running the app. Plain-text passwords are never stored. There is no email verification and no password reset by email. The talks, topics and phrases you enter are held in your Streamlit session while the page is open and are used only to compute your recommendations.</p>
<h3>Analytics and cookies</h3><p>The app itself sets no tracking or advertising cookies and has analytics usage-gathering switched off in its configuration. Streamlit and your hosting provider may keep standard technical logs (such as IP addresses and request times); check the policy of wherever this app is deployed.</p>
<h3>Third parties</h3><p>Fonts are served from this app, not from a font provider. When you follow a \u201cWatch on TED\u201d link you leave this app and TED\u2019s own privacy policy applies.</p>
<h3>Contact</h3><p>No verified contact address is published for this project. Add one here before public deployment.</p></div>""")
C.footer()
