@echo off
REM One-time setup: creates .venv, installs everything and downloads the model.
REM Needs internet (~3 GB for the GPU build of PyTorch + 256 MB model). See README.md.
setlocal
cd /d "%~dp0"

set PY=
py -3.11 --version >nul 2>&1 && set PY=py -3.11
if not defined PY (
    py -3.12 --version >nul 2>&1 && set PY=py -3.12
)
if not defined PY (
    python --version >nul 2>&1 && set PY=python
)
if not defined PY (
    echo [ERROR] Python not found. Install Python 3.11 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause & exit /b 1
)
%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" || (
    echo [ERROR] Python 3.11 or 3.12 is required. Found:
    %PY% --version
    echo Install Python 3.11 from https://www.python.org/downloads/ and run setup.bat again.
    pause & exit /b 1
)
REM PyTorch contains files with very long paths; Windows' default 260-character limit breaks the install
REM when this folder is deep (e.g. Downloads\...\). Stop early with a clear message unless long paths are on.
set LONGPATHS=0
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled 2>nul | find "0x1" >nul && set LONGPATHS=1
for /f %%L in ('powershell -NoProfile -Command "'%~dp0'.Length"') do set PLEN=%%L
if %LONGPATHS%==0 if %PLEN% GTR 50 (
    echo [ERROR] This folder's path is too long for Windows ^(%PLEN% characters^):
    echo     %~dp0
    echo Move the KneeCT3D folder to a short location such as C:\KneeCT3D and run setup.bat again.
    pause & exit /b 1
)

echo Using: %PY%
%PY% --version

if not exist .venv (
    %PY% -m venv .venv || (echo [ERROR] Could not create virtual environment & pause & exit /b 1)
)

nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU found: installing PyTorch with CUDA.
    set TORCH_INDEX=https://download.pytorch.org/whl/cu128
) else (
    echo No NVIDIA GPU found: installing CPU-only PyTorch. Reconstruction will be slow, several minutes per scan.
    set TORCH_INDEX=https://download.pytorch.org/whl/cpu
)

.venv\Scripts\python -m pip install --upgrade pip || goto :fail
.venv\Scripts\python -m pip install torch==2.11.0 --index-url %TORCH_INDEX% || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail

echo.
echo Checking the trained model (model\best.pt)...
.venv\Scripts\python -m knee.download_model || goto :fail

.venv\Scripts\python -c "import torch, monai; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available())" || goto :fail
echo.
echo Setup complete. Run start.bat to launch the web app.
pause
exit /b 0

:fail
echo [ERROR] Installation failed. See the messages above and README.md, section "Troubleshooting".
pause
exit /b 1
