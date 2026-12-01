@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run the setup instructions in README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u invisibility_cloak.py %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    pause
)
exit /b %EXIT_CODE%
