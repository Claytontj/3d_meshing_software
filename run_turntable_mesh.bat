@echo off
setlocal
echo Starting TurntableMesh...
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHONPATH=%~dp0src"
    "%~dp0.venv\Scripts\python.exe" -m turntable_mesh --config "%~dp0config.toml"
) else if exist "%~dp0src\turntable_mesh\__main__.py" (
    set "PYTHONPATH=%~dp0src"
    py -3 -m turntable_mesh --config "%~dp0config.toml"
) else if exist "%~dp0TurntableMesh.exe" (
    "%~dp0TurntableMesh.exe" --config "%~dp0config.toml"
) else (
    echo Could not find a packaged TurntableMesh.exe or a Python source installation.
    set "EXIT_CODE=1"
    goto :finish
)
set "EXIT_CODE=%ERRORLEVEL%"
:finish
if "%EXIT_CODE%"=="0" (
    echo TurntableMesh closed normally.
) else (
    echo TurntableMesh exited with code %EXIT_CODE%.
)
echo Press any key to close this window.
pause >nul
endlocal & exit /b %EXIT_CODE%
