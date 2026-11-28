# Video assets

| Clip | Used on | Notes |
|---|---|---|
| doorway | Home (full-viewport), Login (one page, themed) | reused 3 times |
| cliff | Discover header, Insights band, Help band | bright sky, strong scrim |
| lotus | Recommendations, About, Profile headers | reused 3 times |
| atrium | Library header, Recommendations/About/Profile bands | |
| moss | Insights header, Library band | bright sky, strong scrim |
| islands | Help header, Discover band, Privacy and Terms headers | bright, strong scrim |

All six were re-encoded to 1280 px wide H.264, CRF 28, audio removed, fast-start; about 2 MB in total. Each has a JPEG poster.
Behaviour (tested): the header clip loads when visible, band clips load only when scrolled near, off-screen clips pause,
at most one plays at a time, reduced-motion shows the poster only, and a blocked clip falls back to its poster.

**Reuse:** the brief supplied six clips for a dozen pages, so lotus and doorway repeat three times each.
**Assets that would help most:** a dark, warm, abstract loop for Insights and data pages; a separate calm loop for
Login (so it does not repeat the home doorway); one short loop that is clearly about listening or ideas (speakers,
audiences) for About. Keep new clips under 10 s, 1280 px, no audio.

## Readability over every clip (polish pass)
See `TEST_RESULTS.txt` and `scripts/video_readability.py`: 12 frames per clip with the page scrim applied; lowest estimate 5.81:1 (doorway hero copy), others 7.85:1 or higher. This is an estimate from CSS scrim values. Sizes: 0.11 to 0.41 MB per clip, H.264, no audio. No extra footage is recommended beyond the optional items above.
