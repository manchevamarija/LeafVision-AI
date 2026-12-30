@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PYTHON=%LocalAppData%\Programs\Python\Python312\python.exe"
call SETUP.cmd
if errorlevel 1 goto failed
"%PYTHON%" -u verify_package.py
if errorlevel 1 goto failed
"%PYTHON%" -u external_prepare.py
if errorlevel 1 goto failed
"%PYTHON%" -u external_eval.py
if errorlevel 1 goto failed
echo FINISHED. Send LeafVision_11E_RESULTS.zip
pause
exit /b 0
:failed
echo FAILED - Send entire terminal output. No train was executed.
pause
exit /b 1
