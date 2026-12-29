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
