@echo off
setlocal
cd /d "%~dp0"
if not exist .venv (
  py -3.11 -m venv .venv 2>nul
  if errorlevel 1 python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m fakejob doctor
echo.
echo Setup finished. Next: put fake_job_postings.csv in the data folder, then run train.bat
pause
