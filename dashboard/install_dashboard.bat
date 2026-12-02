@echo off
cd /d "%~dp0.."
if not exist "venv\Scripts\activate.bat" (
  echo AirLLM venv not found in %CD%\venv. Run setup_airllm.bat first.
  pause & exit /b 1
)
call venv\Scripts\activate.bat
pip install flask psutil pypdf python-docx
echo.
echo Dashboard dependencies installed. Start it with dashboard\run_dashboard.bat
pause
