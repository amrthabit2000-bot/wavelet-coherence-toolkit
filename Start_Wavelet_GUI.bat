@echo off
rem Start the wavelet analysis window.
rem On the first run the required packages (numpy, scipy, pandas, matplotlib,
rem openpyxl, python-docx, xlrd) are installed from requirements.txt if any is missing
rem or older than needed (checked by wavelet_coherence\_deps.py).
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from https://www.python.org
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
python -m wavelet_coherence._deps >nul 2>&1
if errorlevel 1 (
    echo Installing the required packages ^(first run only^)...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo The packages could not be installed. Check the internet connection and run:
        echo     python -m pip install -r requirements.txt
        pause
        exit /b 1
    )
)
python -m wavelet_coherence.gui
if errorlevel 1 pause
