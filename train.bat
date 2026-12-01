@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m fakejob train --data data\fake_job_postings.csv %*
pause
