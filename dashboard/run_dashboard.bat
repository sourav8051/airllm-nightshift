@echo off
cd /d "%~dp0"
call "%~dp0..\venv\Scripts\activate.bat"
start "" http://127.0.0.1:7860
python app.py
pause
