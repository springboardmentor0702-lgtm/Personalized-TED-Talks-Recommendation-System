@echo off
rem Launch CURIO from anywhere. Finds the project's .venv if there is one, otherwise uses "python" on PATH.
setlocal
cd /d "%~dp0"
set STREAMLIT_SERVER_ENABLE_STATIC_SERVING=true
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set "PY=python"
if exist "%~dp0..\..\.venv\Scripts\python.exe" set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
rem Optional: set TED_PROJECT_ROOT=D:\TED Talks   (only needed if the app is moved outside the project tree)
"%PY%" -m streamlit run app.py %*
endlocal
