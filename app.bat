@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set FJD_SHARED_HISTORY=1
python -m fakejob app
pause
