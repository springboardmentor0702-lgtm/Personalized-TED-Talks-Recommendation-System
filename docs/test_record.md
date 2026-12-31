# Test record

Run all automated tests with `python -m pytest`.

## Milestone 1 (30 December 2026, Windows 11, Python 3.12)

| Check | Result |
|---|---|
| `python -m pytest` | 35 passed |
| `python prepare_data.py` on the full data | Finished without errors in about 40 seconds |
| Same script run twice | All data files and the report were byte-identical |
| Real download from Zenodo into an empty folder | Checksum correct, files identical to the first copy |
| `milestone1_prepare.py` after removing its duplicated half | Output file byte-identical to before |
| `milestone2_full_eda.py` after the parsing fix | Finished; speakers 6,686 -> 3,353, unreadable related talks 2,166 -> 122 |

### Problems found and fixed

| Problem | How it was found | Fix |
|---|---|---|
| A dance performance was matched to a violin duet | The report showed two 2012 talks pointing to one talk | Performances without speech are matched by speaker. Test added |
| The matching chart left out 292 talks | The bars did not add up to 1,200 | Similarities are limited to 0-1 before counting. Test added |
| Speakers and occupations were misread in the EDA | Entries such as `author']}` in the summary | `parse_list` now reads dictionary cells |

## Milestone 2 (30 December 2026)

| Check | Result |
|---|---|
| `python -m pytest` | 75 passed |
| `python train.py` with a saved Word2Vec model | Finished in 51 seconds |
| `python tune.py --reuse-grid` run twice | The blend scores were the same both times |
| Matrix factorization against the textbook formula | Same numbers |
| Three engines on real requests | Sensible results, about 16 ms per request |
| Hybrid lists of 100 real users | 57% new talks (70% of the catalogue is new), 448 different talks |

### Problems found and fixed

| Problem | How it was found | Fix |
|---|---|---|
| New talks almost never reached the top 10 (2%) | Test with 239 pretend-new talks | Borrowed scores are stretched: 26%, and more right answers |
| Training was about 30 times slower than needed | Measured one equation: 3.2 ms instead of 0.1 ms | One maths thread, set in `tedrec/__init__.py` |
| The best ALS settings were at the edge of the range | Reading the tuning table | Range widened from 27 to 64 combinations |
| Free-text results had no reason | Trying the engine by hand | Reason added, with a test |

Training Word2Vec from scratch after the latest changes was tested in Milestone 4.

## Milestone 3 (30 December 2026)

| Check | Result |
|---|---|
| Metrics against an example worked out by hand | Same numbers |
| `python evaluate.py` | Finished in 47 seconds |
| `python evaluate.py` run twice | Recommender scores identical |
| `python -m pytest` | 84 passed |

The hybrid did not beat ALS on talks with user data (difference -0.001, 95% range -0.003 to 0.002). No setting
was changed after seeing this.

## Milestone 4 (1 January 2027)

| Check | Result |
|---|---|
| `python -m pytest` | 142 passed. 47 of them open the pages of the app and click buttons |
| Full run in an empty folder: new environment, install, data, training, evaluation, all tests | Finished without errors in about 10 minutes |
| `python tune.py` in the same folder | Finished in 12 minutes and chose the same settings |
| The 23 report files made there: data, features, tuning, evaluation | Byte-identical to the ones in this repository |
| The finished app started in that folder and used in the browser | Worked, no errors in the log, about 280 MB of memory |
| All 8 pages with an empty and a filled profile, at normal and at phone width | No errors, and nothing wider than the screen |
| `--server.address localhost` | The app answers on this computer only |
| Slides opened in PowerPoint 2013, every slide checked | 12 slides, no overlaps or cut-off text |
| Links between the documents | All 44 work |
| `requirements-lock.txt` | Lists the 54 packages of that new environment, `pip check` found no conflict |

In the empty folder, the two data files were copied in. The download itself was tested in Milestone 1.

### Problems found and fixed

| Problem | How it was found | Fix |
|---|---|---|
| The profile disappeared when a button opened another page | Using the app in the browser | `persist_state="session"`, with a test |
| The blend weight went back to 0.60 on "Why this talk?" | Trying it by hand | Same fix, with a test |
| The app showed 0.033 where the document says 0.032 | Comparing page and document | Results are saved with 6 decimals, not 4 |
| Warnings when a user likes every talk | A new test | `scale` in `tedrec/hybrid.py` rewritten. Scores did not change |
| The score was cut off ("1...") in a narrow window | Taking pictures for the slides | The score has its own place on the card |

Not tested: other people opening the app over a network, a server, macOS or Linux, many users at the same time.
