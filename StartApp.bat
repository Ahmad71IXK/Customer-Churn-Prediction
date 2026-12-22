@echo off
setlocal
cd /d "%~dp0"
set "APP_PYTHON=.venv\Scripts\python.exe"
if not exist "%APP_PYTHON%" set "APP_PYTHON=..\.venv\Scripts\python.exe"
if not exist "%APP_PYTHON%" (
    echo First, set up Python 3.12 and run these commands in the project folder:
    echo py -3.12 -m venv .venv
    echo .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)
"%APP_PYTHON%" -c "from app import app; import threading, webbrowser; threading.Timer(1.5, webbrowser.open, args=['http://127.0.0.1:5055']).start(); app.run(host='127.0.0.1', port=5055, debug=False)"
if errorlevel 1 pause
