@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
call SETUP.cmd
if errorlevel 1 goto failed
"%PYTHON%" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo FAILED - Send the full console output.
pause
exit /b 1
