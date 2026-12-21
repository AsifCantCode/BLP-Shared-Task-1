@echo off
REM Runs bk_v1.ipynb from top to bottom without opening Jupyter. Settings come from its Cell 1.
REM The executed notebook (with all outputs) is saved as bk_v1_last_run.ipynb; progress goes to run_log.txt.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
call conda activate banglaknight
echo Training started %DATE% %TIME% > run_log.txt
echo Training started. Keep this window open. Progress: run_log.txt, results: runs\
jupyter nbconvert --to notebook --execute bk_v1.ipynb --output bk_v1_last_run.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=banglaknight >> run_log.txt 2>&1
if errorlevel 1 (echo FAILED %DATE% %TIME% >> run_log.txt & echo Training FAILED - see run_log.txt) else (echo FINISHED %DATE% %TIME% >> run_log.txt & echo Training finished.)
pause
