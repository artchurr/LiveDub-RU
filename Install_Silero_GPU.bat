@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo LiveDub RU - Silero TTS for NVIDIA GPU
echo ========================================
where py >nul 2>nul
if errorlevel 1 goto no_python
py -3.12 -m pip install --upgrade pip
if errorlevel 1 goto failed
py -3.12 -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto failed
echo.
echo PyTorch CUDA installed. Silero model will download on first launch of the voice engine.
echo This download is required only once; after caching, synthesis can work offline.
pause
exit /b 0
:no_python
echo Python 3.12 launcher not found.
pause
exit /b 1
:failed
echo Installation failed. Check internet connection and NVIDIA driver compatibility.
pause
exit /b 1
