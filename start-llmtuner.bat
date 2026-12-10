@echo off
setlocal
cd /d "%~dp0"
set LLMTUNER_ROOT=%~dp0

REM Cleanly stop any previous LLMtuner / llama-server instance before launching
taskkill /F /IM LLMtuner.exe >nul 2>&1
taskkill /F /IM ag-llm.exe >nul 2>&1
taskkill /F /IM llama-server.exe >nul 2>&1

if exist "%~dp0LLMtuner.exe" (
    "%~dp0LLMtuner.exe" serve --open %*
) else (
    "%~dp0target\release\LLMtuner.exe" serve --open %*
)
