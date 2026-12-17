@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first.
  pause
  exit /b 1
)
echo Checking Vision2Model runtime...
".venv\Scripts\python.exe" generate_3d.py --doctor
if errorlevel 1 (
  echo Setup incomplete. Run setup.cmd or download_weights.py as indicated above.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" webui.py %*
if errorlevel 1 pause
