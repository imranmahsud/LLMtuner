$env:OPENAI_BASE_URL    = "http://127.0.0.1:8080/v1"
$env:OPENAI_API_KEY     = "LLMtuner-local"
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"
$env:ANTHROPIC_API_KEY  = "LLMtuner-local"
$env:OLLAMA_HOST        = "http://127.0.0.1:8080"

Write-Host "[LLMtuner] Universal Harness Environment Active -> http://127.0.0.1:8080" -ForegroundColor Green
Write-Host "  OpenAI / Codex / Aider / CrewAI : $env:OPENAI_BASE_URL"
Write-Host "  Claude Code / Anthropic SDK     : $env:ANTHROPIC_BASE_URL"
Write-Host "  Ollama Compatible Clients       : $env:OLLAMA_HOST"
