@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "openclip.npz" (
  echo Please restore the course data first. See README.md.
  pause
  exit /b 1
)
if exist ".web-venv\Scripts\python.exe" goto use_venv
python -B -c "import numpy, PIL, fastapi, uvicorn, matplotlib, multipart" >nul 2>&1
if not errorlevel 1 (
  python -B app.py --open
  goto finish
)
echo Creating a local Python environment for the web app...
python -m venv --system-site-packages .web-venv
if errorlevel 1 goto failed
:use_venv
".web-venv\Scripts\python.exe" -B -c "import numpy, PIL, fastapi, uvicorn, matplotlib, multipart" >nul 2>&1
if not errorlevel 1 goto launch
".web-venv\Scripts\python.exe" -m pip install -r requirements-web.txt
if errorlevel 1 goto failed
:launch
".web-venv\Scripts\python.exe" -B app.py --open
:finish
if not errorlevel 1 exit /b 0
:failed
echo Please see README.md for manual setup.
pause
exit /b 1
