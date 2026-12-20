@echo off
REM Launches the web app at http://127.0.0.1:8000 and opens it in the browser.
REM To allow other computers on the network to connect, replace 127.0.0.1 with 0.0.0.0 below (see README.md).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo [ERROR] Run setup.bat first.
    pause & exit /b 1
)
if not exist model\best.pt (
    echo [ERROR] The model file model\best.pt is missing. Run setup.bat again to download it.
    pause & exit /b 1
)
set KNEE_CKPT=model\best.pt
echo Starting... the browser opens in a few seconds. Keep this window open; close it to stop the app.
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
pause
