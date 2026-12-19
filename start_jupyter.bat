@echo off
REM Opens Jupyter in this folder with the banglaknight env. Keep the window open while you work.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
call conda activate banglaknight
echo Starting Jupyter in %CD% - keep this window open while you work.
jupyter notebook
pause
