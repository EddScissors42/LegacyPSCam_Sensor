@echo off
rem Skalitz Studio - opens the local development viewer (tools\skalitz_studio.py). Not part of the app build.
rem Extra arguments are passed through, e.g.:  "Skalitz Studio.cmd" --mode webcam --camera 0
setlocal
cd /d "%~dp0"
title Skalitz Studio
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 "%~dp0tools\skalitz_studio.py" %*
) else (
    python "%~dp0tools\skalitz_studio.py" %*
)
if errorlevel 1 (
    echo.
    echo Skalitz Studio closed with an error. Check the messages above.
    pause
)
endlocal
