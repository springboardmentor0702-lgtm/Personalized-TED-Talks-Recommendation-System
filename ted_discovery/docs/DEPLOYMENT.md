# Deployment

Status: **local run verified on Linux (Streamlit 1.67). Windows and any real server deployment were NOT tested.**

## Requirements
Python 3.10+, packages in `requirements.txt`. The app needs the ORIGINAL project's `data_manager.py`, `recommendation_engine.py`, dataset and trained model files (it never modifies them). It finds them by walking up the folder tree, or via `TED_PROJECT_ROOT`.

## Local (Linux / macOS)
```
cd ted_discovery
pip install -r requirements.txt
export TED_PROJECT_ROOT=/path/to/TED_Talks      # only if this folder is not inside the project tree
python3 -m streamlit run app.py --server.enableStaticServing true
```
Open http://localhost:8501. First load takes a few seconds (matrices load once, then are cached).

## Local (Windows, untested)
Put the folder inside the project tree (or set `TED_PROJECT_ROOT=D:\TED Talks`), `pip install -r requirements.txt`, double-click `run_windows.bat`.

## Server (trusted network only)
```
CURIO_DB_PATH=/var/lib/curio/curio.db TED_PROJECT_ROOT=/srv/TED_Talks \
python3 -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableStaticServing true --server.headless true
```
- Keep `enableStaticServing` on: the videos and fonts are served from `static/`.
- Put it behind a reverse proxy with HTTPS (nginx or Caddy; WebSocket upgrade must be enabled for Streamlit). Set `CURIO_PUBLIC_URL=https://your.host` so reset links are correct.
- Password-reset email: set `CURIO_SMTP_HOST`, `CURIO_SMTP_PORT`, `CURIO_SMTP_SECURITY` (ssl/starttls), `CURIO_SMTP_USER`, `CURIO_SMTP_PASSWORD`, `CURIO_MAIL_FROM`. Not tested with a real provider.
- Back up the SQLite file at `CURIO_DB_PATH` (accounts, sessions, saved talks).
- **Do not expose publicly**: the session cookie is JavaScript-set (not HttpOnly). See `SECURITY_AND_COOKIES.md`.

## Troubleshooting
| Symptom | Fix |
|---|---|
| "Could not find data_manager.py" | set `TED_PROJECT_ROOT` |
| Videos missing, plain background | start with `--server.enableStaticServing true` |
| Code or theme change not showing | restart the server (Python and theme edits need it) |
| Reset email never arrives | SMTP not configured; use `CURIO_DEV_RESET=1` locally |
