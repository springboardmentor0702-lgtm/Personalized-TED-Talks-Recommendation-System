import streamlit as st

import components as C
import data_access as da

C.page_open("about", "About", "A recommender that<br>reads the <em>transcripts.</em>",
            "CURIO helps you find TED Talks worth your time, starting from what you already like or what you are curious about, and tells you why each talk was chosen.")
store = C.get_store_or_stop()
df, log = store.df, da.cleaning_summary()

if log:
    PROCESSING = (f"<p>The source catalogue holds {log['raw_shape'][0]:,} talks and {log['raw_shape'][1]} raw columns. Cleaning removed no rows: there were "
                  f"{log['duplicate_rows']} duplicate rows and {log['duplicate_talk_id']} duplicate IDs. Text fields were whitespace-normalised, string-encoded lists were "
                  f"parsed into topic tags and speakers, {log['all_speakers_missing_filled_from_speaker_1']} missing speaker lists were filled from the lead speaker, and missing "
                  "comment counts were set to zero with a flag. Five talks have no transcript and are handled by the tag fallback.</p>")
else:
    PROCESSING = ("<p>Text fields were whitespace-normalised and string-encoded lists were parsed into topic tags and speakers. "
                  "Five talks have no transcript and are handled by the tag fallback. (cleaning_log.json was not found, so the cleaning counts are omitted.)</p>")
st.html(f"""<div class="cols-4" style="margin-bottom:2.4rem">
<div class="num-block"><div class="big">{len(df):,}</div><div class="cap">talks indexed</div></div>
<div class="num-block"><div class="big">{len(store.topics)}</div><div class="cap">distinct topic tags</div></div>
<div class="num-block"><div class="big">{df['speaker_1'].nunique():,}</div><div class="cap">lead speakers</div></div>
<div class="num-block"><div class="big">{df['published_year'].min()} to {df['published_year'].max()}</div><div class="cap">publication years</div></div></div>""")

st.html(f"""<div class="prose">
<h3>Objective</h3>
<p>Help people discover relevant TED Talks from their interests, talks they already liked, selected topics and natural-language ideas, with a transparent reason for every suggestion.</p>
<h3>Methodology</h3>
<p>CURIO is a <strong>content-based</strong> recommender. Each talk becomes a vector, and talks are ranked by <strong>cosine similarity</strong> to your query. The selected model, <em>transcript-primary with a tag fallback</em>, scored the best of five approaches in the offline evaluation (see Insights).</p>
<h3>Data processing</h3>
{PROCESSING}
<h3>Feature extraction</h3>
<p><strong>Transcripts:</strong> TF-IDF with unigrams and bigrams, English stop words removed, sublinear term frequency, and a vocabulary of {len(store.vec_t.vocabulary_):,} terms.
<strong>Tags:</strong> every topic tag is a single token, so a multi-word tag such as <code>global issues</code> is never split. Free-text phrases are projected into both spaces and blended (70% transcript, 30% tags by default).</p>
<h3>Model approaches</h3>
<p>Transcript-primary, transcript-only, tags-only, a 50:50 combination and a popularity baseline. Collaborative filtering is intentionally absent: the dataset has aggregate view counts but no user-level interactions, and we do not fabricate any.</p>
<h3>Technologies</h3>
<p>Python, Streamlit, pandas, NumPy, SciPy, scikit-learn (TF-IDF) and joblib. Similarity matrices ({len(df):,} \u00d7 {len(df):,}) are memory-mapped. Typography: Fraunces, Plus Jakarta Sans and IBM Plex Mono, self-hosted under the SIL Open Font License.</p>
</div>""")
C.vband("about", "Built on <em>what was said.</em>", "Transcripts, topic tags and a fair test.")
C.footer()
