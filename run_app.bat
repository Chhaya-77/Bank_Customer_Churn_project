@echo off
echo Starting Streamlit App for Bank Customer Churn...
cd /d "%~dp0"
if exist ".\.venv\Scripts\streamlit.exe" (
    ".\.venv\Scripts\streamlit.exe" run app.py
) else (
    py -3.12 -m streamlit run app.py
)
pause
