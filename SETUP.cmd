@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
"%PYTHON%" -c "import torch,torchvision,streamlit,cv2,matplotlib,PIL,numpy" >nul 2>&1
if not errorlevel 1 exit /b 0
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
"%PYTHON%" -c "import torch,torchvision,streamlit,cv2,matplotlib,PIL,numpy"
exit /b %errorlevel%
