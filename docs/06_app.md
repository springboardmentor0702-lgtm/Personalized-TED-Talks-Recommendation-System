# 6. The app and deployment (Module 6)

Start it with `.\.venv\Scripts\python.exe -m streamlit run app.py`. It opens at http://localhost:8501.
Stop it with Ctrl+C in the terminal.

## The pages

The sidebar holds the user's profile and is the same on every page: talks, topics, own words and filters.

| Page | What it shows | File in `app_pages/` |
|---|---|---|
| Home | The catalogue in numbers and where to start | `home.py` |
| Search | Talks by title, speaker, topic or description | `search.py` |
| Hybrid, Content-based, Collaborative | Ranked talks with score, reasons, topics, description and link | `recommend.py` |
| Talk details | One talk, similar talks, talks liked by the same people | `details.py` |
| Why this talk? | The calculation behind one recommendation | `explain.py` |
| Evaluation | All test results, read from `reports/evaluation` | `results.py` |

| | |
|---|---|
| ![Home](screenshots/home.jpg) Home | ![Search](screenshots/search.jpg) Search |
| ![Content-based](screenshots/content.jpg) Content-based | ![Collaborative](screenshots/collaborative.jpg) Collaborative |
| ![Details](screenshots/details.jpg) Talk details | ![Evaluation](screenshots/evaluation.jpg) Evaluation |

**The explanation page**, here for a talk that is newer than the user data:

![Explanation](screenshots/explanation.jpg)

## What happens after a click

1. Streamlit runs `app.py` again from top to bottom. That is how Streamlit always works.
2. The models are **not** loaded again. `st.cache_resource` keeps them in memory.
3. `common.profile()` collects the sidebar inputs as one dictionary.
4. `Recommender.recommend()` in `tedrec/hybrid.py` returns the ranked talks. This takes about 16 ms.
5. `common.talk_card()` draws each talk.

The app contains no machine learning of its own. It only shows what `tedrec/` calculates, so the same code is
tested, evaluated and used.

## Problems the app handles

| Situation | What the user sees |
|---|---|
| Models are missing | Which two commands to run |
| Evaluation results are missing | Which command to run |
| Empty profile | The most viewed talks and an example button |
| Liked talks without user data | Content-based results and a note |
| Wrong talk ID in the address | "There is no talk with the ID ..." and a list to choose from |
| Search without a match | The closest talks by what is said in them, or advice |
| Filters that no talk fits | Advice to relax them |
| Titles with `$`, `[` or `:` | Shown as normal text, not as formatting |

## Deployment

| Way | Status |
|---|---|
| On your own computer | Tested, see the README |
| For others in the same network | Not tested by us |
| On your own server | Not tested by us |
| Streamlit Community Cloud | Not possible as it is, see below |

**Same network.** Streamlit prints a "Network URL" when it starts. Other people in the same Wi-Fi can open it.
Windows may ask whether to allow this. To keep the app private to your computer, add
`--server.address localhost` to the start command.

**Own server.** Follow the README on the server: install, add the talk data, run `prepare_data.py` and
`train.py`, then start the app. It needs about 300 MB of memory. The app has no login, so put it behind a
password or a private network.

**Why not Streamlit Community Cloud?** It copies everything it needs from GitHub. Our data and trained models
are not on GitHub, because the licences do not clearly allow it. Before publishing the app online, ask
the dataset authors for permission, and keep it non-commercial.

## Questions your mentor may ask

**Why Streamlit and not Flask or React?**
Streamlit turns Python into a web page without HTML or JavaScript. That fits a data project. For thousands of
users, a separate web server and front end would be better.

**What was the hardest bug in the app?**
The profile disappeared when a button on a page opened another page, although it survived the menu. Streamlit
forgets inputs on such a change unless `persist_state="session"` is set. A test now repeats exactly those clicks.

**Is the score a probability?**
No. 1.00 is the highest score possible for this user. A score of 0.8 does not mean an 80% chance.

**Does the app store personal data?**
No. The profile lives in the memory of the browser session and is gone after a reload. Streamlit's usage
statistics are turned off.
