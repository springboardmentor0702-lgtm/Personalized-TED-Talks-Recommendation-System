import streamlit as st

import components as C

C.page_open("terms", "Terms of use", "The <em>fine</em> print.")
st.html("""<div class="prose">
<h3>Purpose</h3><p>CURIO is an independent academic project that demonstrates content-based recommendation. It is provided as is, without warranty.</p>
<h3>Content</h3><p>Talk titles, descriptions, speaker names and links belong to TED Conferences, LLC and the respective speakers. They are shown for discovery and education, and every link leads to the original page. This project is not affiliated with, sponsored by or endorsed by TED.</p>
<h3>Recommendations</h3><p>Suggestions are produced by statistical similarity and may be imperfect. Offline evaluation scores describe agreement with TED\u2019s editorial related-talk links, not user satisfaction.</p>
<h3>Acceptable use</h3><p>Please do not attempt to disrupt the service or scrape it at volume.</p></div>""")
C.footer()
