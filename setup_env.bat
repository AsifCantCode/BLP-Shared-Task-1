@echo off
setlocal
cd /d "%~dp0"
set LOG=%~dp0setup_log.txt
echo BanglaKnight environment setup - %DATE% %TIME% > "%LOG%"

echo.
echo === BanglaKnight setup: this downloads about 3 GB and can take 10-30 minutes. ===
echo === Keep this window open. Full output goes to setup_log.txt                  ===
echo.

REM Sets up the banglaknight conda env (Python 3.11, PyTorch 2.6.0 + CUDA 12.4) on Windows.
REM Double-click it from the repo root. Output goes to setup_log.txt (git-ignored).

REM ---------- 1. GPU driver ----------
echo [1/6] Checking NVIDIA driver...
echo. >> "%LOG%" & echo ===== nvidia-smi ===== >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
if errorlevel 1 echo   WARNING: nvidia-smi failed - see setup_log.txt

REM ---------- 2. Find conda ----------
echo [2/6] Looking for conda...
set CONDA_ACT=
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do (
  if not defined CONDA_ACT if exist "%%~D\Scripts\activate.bat" set "CONDA_ACT=%%~D\Scripts\activate.bat"
)
if not defined CONDA_ACT (
  echo ===== conda NOT FOUND in the usual folders ===== >> "%LOG%"
  echo   ERROR: conda not found. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html and run this again.
  goto :end
)
echo conda: %CONDA_ACT% >> "%LOG%"
call "%CONDA_ACT%"

REM ---------- 3. Create env ----------
echo [3/6] Creating the banglaknight environment (Python 3.11)...
echo. >> "%LOG%" & echo ===== conda create ===== >> "%LOG%"
call conda env list | findstr /b /c:"banglaknight " >nul
if errorlevel 1 (
  call conda create -n banglaknight python=3.11 -y >> "%LOG%" 2>&1
) else (
  echo env already exists, reusing it >> "%LOG%"
)
call conda activate banglaknight
if errorlevel 1 (
  echo   ERROR: could not activate banglaknight - see setup_log.txt
  goto :end
)

REM ---------- 4. PyTorch cu124 ----------
echo [4/6] Installing PyTorch 2.6.0 + CUDA 12.4 (large download)...
echo. >> "%LOG%" & echo ===== pip torch ===== >> "%LOG%"
python -m pip install --upgrade pip >> "%LOG%" 2>&1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 >> "%LOG%" 2>&1

REM ---------- 5. Other libraries ----------
echo [5/6] Installing transformers, sentencepiece, scikit-learn, pandas, jupyter...
echo. >> "%LOG%" & echo ===== pip libraries ===== >> "%LOG%"
python -m pip install -r requirements.txt >> "%LOG%" 2>&1
python -m ipykernel install --user --name banglaknight --display-name "Python (banglaknight)" >> "%LOG%" 2>&1

REM ---------- 6. Verify ----------
echo [6/6] Checking the GPU from PyTorch...
echo. >> "%LOG%" & echo ===== VERIFY ===== >> "%LOG%"
python -c "import torch, transformers, sklearn, pandas, sentencepiece; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('bf16', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else 'n/a'); print('transformers', transformers.__version__, '| sklearn', sklearn.__version__, '| pandas', pandas.__version__)" >> "%LOG%" 2>&1
type "%LOG%" | findstr /c:"torch " /c:"gpu " /c:"bf16" /c:"transformers "

:end
echo.
echo === Finished. Tell Claude "done" and it will read setup_log.txt. ===
echo. >> "%LOG%" & echo ===== END %DATE% %TIME% ===== >> "%LOG%"
pause
