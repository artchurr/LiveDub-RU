@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto no_python
py -3.12 run.py
if errorlevel 1 pause
exit /b 0
:no_python
echo ERROR: Python Launcher was not found.
echo Install Python 3.12 x64 first.
pause
exit /b 1
