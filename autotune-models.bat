@echo off
setlocal
cd /d "%~dp0"
set LLMTUNER_ROOT=%~dp0

echo ======================================================================
echo   LLMtuner Universal Hardware Auto-Tuner ^(Saves Fastest Setup Per Model^)
echo ======================================================================
if "%~1"=="" (
    "%~dp0LLMtuner.exe" autotune all
) else (
    "%~dp0LLMtuner.exe" autotune %*
)
echo.
echo Optimal speed profiles saved to profiles\optimal_profiles.json.
echo Every time you select a model in the dropdown, its fastest setup will load automatically.
pause
