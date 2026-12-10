$epFile = Join-Path $PSScriptRoot "active_endpoint.json"
$baseUrl = "http://127.0.0.1:8080"
if (Test-Path $epFile) {
    try {
        $ep = Get-Content $epFile -Raw | ConvertFrom-Json
        if ($ep.url) { $baseUrl = $ep.url }
    } catch {}
}

$env:OPENAI_BASE_URL    = "$baseUrl/v1"
$env:OPENAI_API_KEY     = "LLMtuner-local"
$env:ANTHROPIC_BASE_URL = "$baseUrl"
$env:ANTHROPIC_API_KEY  = "LLMtuner-local"
$env:OLLAMA_HOST        = "$baseUrl"

Write-Host "[LLMtuner] Universal Harness Environment Active -> $baseUrl" -ForegroundColor Green
Write-Host "  OpenAI / Codex / Aider / CrewAI : $env:OPENAI_BASE_URL"
Write-Host "  Claude Code / Anthropic SDK     : $env:ANTHROPIC_BASE_URL"
Write-Host "  Ollama Compatible Clients       : $env:OLLAMA_HOST"
