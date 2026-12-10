@echo off
setlocal
cd /d "%~dp0"
set LLMTUNER_ROOT=%~dp0
set OPENAI_BASE_URL=http://127.0.0.1:8080/v1
set OPENAI_API_KEY=LLMtuner-local
set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_API_KEY=LLMtuner-local
set OLLAMA_HOST=http://127.0.0.1:8080

if exist "%~dp0LLMtuner.exe" (
    start "" http://127.0.0.1:8080/hud
    "%~dp0LLMtuner.exe" serve %*
) else (
    start "" http://127.0.0.1:8080/hud
    "%~dp0target\release\LLMtuner.exe" serve %*
)
