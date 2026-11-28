import streamlit as st

import components as C

C.page_open("help", "Help", "Questions,<br><em>answered.</em>", "A short guide to using CURIO, and to what its numbers do and do not mean.")
st.html('<div class="cols-3" style="margin-bottom:2.6rem">'
        '<div class="step"><div class="n">01</div><h4>Tell us what you like</h4><p>On Discover, search for talks you loved, choose topics, or type a phrase. Any one is enough.</p></div>'
        '<div class="step"><div class="n">02</div><h4>Read the shortlist</h4><p>The strongest match gets the spotlight. Each talk says why it was chosen and which topics it shares with you.</p></div>'
        '<div class="step"><div class="n">03</div><h4>Keep pulling the thread</h4><p>Choose \u201cMore like this\u201d on any talk to restart from it, or browse the Library.</p></div></div>')
QA = [
    ("How does CURIO choose talks?", "It compares the words speakers used (and TED\u2019s topic tags) with your input using TF-IDF and cosine similarity, then ranks every talk. There is no hidden popularity boost."),
    ("What does the score mean?", "A cosine similarity from 0 to 1 between your query and the talk. It ranks talks against each other. A score of 0.15 can still be a top result, because transcripts are long and share few exact words."),
    ("Why do I need only one input?", "Each input (liked talks, topics, a phrase) produces its own ranking. With several, the scores are averaged into a blended score that you can see broken down in the comparison table."),
    ("Which model should I choose?", "Leave it on transcript-primary unless you are curious. It scored highest in offline testing. Popularity ignores your input and exists only as a baseline."),
    ("Is there collaborative filtering?", "No. That would need data about which users watched or rated which talks, and this dataset has none. We chose not to invent any."),
    ("Does a high offline metric mean I will like the results?", "Not necessarily. Offline metrics check agreement with TED\u2019s own related-talk links. They are a useful sanity check, not a measure of satisfaction."),
    ("My phrase returned nothing.", "The model only knows words found in the talks. Try concrete nouns and verbs (\u201csleep memory\u201d, \u201cocean plastic\u201d) rather than very short or rare words."),
    ("Where do the links go?", "Every \u201cWatch on TED\u201d link opens the talk\u2019s original page on ted.com in a new tab."),
    ("Is my data stored?", "Browsing needs no account and there is no tracking. If you sign up, your name, email, a salted password hash and your saved talks are stored in a local database on the machine running CURIO. See Privacy."),
]
for q, a in QA:
    with st.expander(q):
        st.write(a)
st.html('<div style="height:1.4rem"></div><div class="label">Keyboard and accessibility</div><p class="prose" style="margin-top:.5rem">All controls are reachable with Tab; focus rings follow the palette. Colour is never the only carrier of meaning, and motion on the home page respects your system\u2019s reduced-motion setting.</p>')
C.vband("help", "Still curious? <em>Start with one idea.</em>", "Discover takes under a minute.")
C.footer()
