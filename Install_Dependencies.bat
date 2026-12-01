@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo LiveDub RU - dependency installation
echo ========================================
where py >nul 2>nul
if errorlevel 1 goto no_python
py -3.12 --version
if errorlevel 1 goto no_py312
echo.
echo Installing required packages...
py -3.12 -m pip install --upgrade pip
if errorlevel 1 goto install_error
py -3.12 -m pip install -r requirements.txt
if errorlevel 1 goto install_error
echo.
echo Installation completed successfully.
pause
exit /b 0
:no_python
echo ERROR: Python Launcher (py.exe) was not found.
echo Install Python 3.12 x64 and enable the Python Launcher option.
pause
exit /b 1
:no_py312
echo ERROR: Python 3.12 was not found.
echo Install Python 3.12 x64, then run this file again.
pause
exit /b 1
:install_error
echo.
echo ERROR: Package installation failed. Check your internet connection.
pause
exit /b 1
