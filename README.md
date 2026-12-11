# LLMtuner — Local LLM Auto-Tuner & Multi-Protocol Gateway

High-speed local LLM runner, automatic per-model hardware tuner, live telemetry Web HUD (`http://127.0.0.1:8080/hud`), and 3-protocol API gateway (**OpenAI** + **Anthropic / Claude Code** + **Ollama**).

> **Note on Repository Contents**: Model weights (`.gguf`) and prebuilt `llama.cpp` engine binaries (`engine/`) are excluded from this repository to keep it lightweight. Use the included download scripts or direct HuggingFace links below to fetch models on demand.

---

## 1. Key Features

- **Per-Model Hardware Auto-Tuner**: Benchmarks `AVX2` (physical cores vs SMT), `Vulkan` GPU, `NGram` speculative decoding, and native `MTP` / `DFlash` draft models, then saves the fastest configuration per machine and model to `profiles/optimal_profiles.json`.
- **Automatic Profile Switching**: Selecting a model in the Web HUD or via API loads its optimal backend, thread split, and speculative decoding mode automatically.
- **3-Protocol Universal Gateway (`http://127.0.0.1:8080`)**:
  - **OpenAI**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`
  - **Anthropic / Claude Code**: `/v1/messages`, `/v1/messages/count_tokens` (streaming + tool calls)
  - **Ollama**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/version`
- **Live Telemetry Web HUD**: Monitor tokens/sec, prompt eval speed, speculative acceptance rate, free OS/UMA memory, and switch models or trigger benchmarks from `http://127.0.0.1:8080/hud`.
- **Zero-Dependency Downloaders**: `download-models.bat` uses 24-stream parallel Python when available and falls back to built-in Windows `curl.exe` with resume support.

---

## 2. OS & Hardware Compatibility

| Platform | Status | Details |
|---|---|---|
| **Windows 10 / 11 (x64)** | **Natively Supported** | Primary target. Uses Win32 APIs (`GlobalMemoryStatusEx`, `HIGH_PRIORITY_CLASS`, EcoQoS bypass, Job Objects) in `src/win_tuner.rs` and Windows `llama-server.exe` backends. |
| **Linux (x86_64)** | **Not Native (Client / Porting)** | Current `v1.0.0` source depends on `windows-sys` (`src/win_tuner.rs`) and `.exe`/`.bat` launchers. To run on Linux, either:<br>1. **Connect from Linux** to an LLMtuner gateway running on a Windows host over HTTP.<br>2. **Run under Wine / Proton** (CPU backend works; Vulkan depends on Wine Vulkan ICD).<br>3. **Port natively** by gating `src/win_tuner.rs` behind `#[cfg(windows)]` with a `/proc/meminfo` + `nice` `#[cfg(unix)]` fallback and supplying Linux `llama-server` binaries. |
| **macOS (Apple Silicon / Intel)** | **Not Native (Client Only)** | Not supported as a host binary (`windows-sys` + x86-64-v3 flags in `.cargo/config.toml`). macOS clients can connect to a Windows LLMtuner host via OpenAI/Anthropic/Ollama endpoints. |
| **CPU Requirement** | **x86-64-v3** | Compiled with `AVX2`, `FMA`, `BMI2`, `F16C`, `LZCNT`, `POPCNT` (Intel Haswell 4th-gen+ / AMD Excavator or Ryzen+). |
| **GPU Acceleration** | **Vulkan 1.3** | Supports AMD Radeon (iGPU/dGPU), Intel Iris/Arc, and NVIDIA GTX/RTX via `engine/vulkan/llama-server.exe`. |

---

## 3. Benchmark Results & Model Download Links

**Reference Hardware**: `AMD Ryzen 5 PRO 5650U with Radeon Graphics` (`6C/12T`, `353.3 GFLOPS` FP32 FMA, `29.16 GB/s` DDR4-3200 Read, `AMD Radeon Vega 7 UMA Vulkan 1.3`).

| Model | Size (GiB) | Active Params | Best Setting (Ryzen 5650U) | Peak Read (tok/s) | Peak Write (tok/s) | Direct `.gguf` Download |
|---|---:|---|---|---:|---:|---|
| **Gemma-4-E2B-IT** | 2.98 | `2.0B` | `AVX2 6C/12T + Native MTP` | **278.9** | **21.5** | [Model](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf) · [MTP Draft](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf) |
| **Qwen3.5-2B** | 1.25 | `2.0B` | `AVX2 6C/12T + NGram Spec` | **123.3** | **23.1** | [Qwen3.5-2B-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-Q4_K_XL.gguf) |
| **LFM3-1.7B** | 1.72 | `1.7B` | `Vega 7 Vulkan GPU` | **99.9** | **19.9** | [LFM3-1.7B-Q8_0.gguf](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf) |
| **LFM2.5-8B-A1B** | 4.80 | `1.0B / 8.5B` | `AVX2 6C/12T (Spec OFF)` | **96.0** | **30.1** | [LFM2.5-8B-A1B-Q4_K_M.gguf](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf) |
| **Gemma-4-E4B-IT** | 4.73 | `4.0B` | `AVX2 6C/12T + Native MTP` | **73.9** | **12.7** | [Model](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf) · [MTP Draft](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf) |
| **Phi-4-Mini-R** | 2.32 | `3.8B` | `AVX2 6C/12T (Spec OFF)` | **56.3** | **13.1** | [Phi-4-mini-reasoning-Q4_K_M.gguf](https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf) |
| **Ministral-3-3B** | 2.04 | `3.0B` | `AVX2 6C/12T (Spec OFF)` | **52.3** | **12.4** | [Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf) |
| **Qwen3.5-4B** | 2.52 | `4.2B` | `AVX2 6C/12T (Spec OFF)` | **48.7** | **11.1** | [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) |
| **Qwen4-35B-A3B** | 16.42 | `3.0B / 35B` | `AVX2 6C/12T (Spec OFF)` | **30.6** | **9.3** | [Part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) · [Part 2](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf) · [DFlash](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf) |

See [MODELS_AND_BENCHMARKS.md](MODELS_AND_BENCHMARKS.md) for the complete 36-run multi-setting benchmark matrix and raw numbers in [benchmarks/benchmark_results.json](benchmarks/benchmark_results.json).

---

## 4. Quick Start (Windows x64)

### Option A: Building from Source
1. **Prerequisites**: Install the [Rust toolchain](https://rustup.rs/) (MSVC target) on Windows x64.
2. **Build `LLMtuner.exe`**:
   ```powershell
   cargo build --release
   Copy-Item target\release\LLMtuner.exe .\LLMtuner.exe
   ```
3. **Add `llama.cpp` Engine Binaries**:
   Download the official Windows `llama.cpp` release binaries (`llama-bXXXX-bin-win-avx2-x64.zip` and `llama-bXXXX-bin-win-vulkan-x64.zip` from [ggerganov/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)) and extract them into:
   - `engine\cpu\` (`llama-server.exe` + CPU DLLs)
   - `engine\vulkan\` (`llama-server.exe` + `ggml-vulkan.dll` + DLLs)

### Option B: Download Models & Launch
1. **Download Models**:
   ```bat
   download-models.bat list
   download-models.bat small-pack
   download-models.bat gemma-4-e2b
   ```
   Or drop any custom `.gguf` file into `models\<model-name>\` (if it has a companion `mtp-*.gguf` or `dflash-*.gguf`, place it in the same folder for automatic pairing).
2. **Start the Server & Web HUD**:
   Double-click `start-llmtuner.bat` or run:
   ```powershell
   .\LLMtuner.exe serve
   ```
   Open `http://127.0.0.1:8080/hud` in your browser.
3. **Run Hardware Auto-Tune**:
   Double-click `autotune-models.bat` or run:
   ```powershell
   .\LLMtuner.exe autotune all
   ```

---

## 5. Connecting Coding & Agent Harnesses

Load all three protocol environment variables in PowerShell:
```powershell
. .\harness-env.ps1
```

1. **Claude Code / Anthropic SDK**:
   ```powershell
   $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"
   $env:ANTHROPIC_API_KEY  = "LLMtuner-local"
   claude --model default
   ```
2. **OpenAI SDK / Codex CLI / Aider / Cline / Cursor**:
   ```powershell
   $env:OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"
   $env:OPENAI_API_KEY  = "LLMtuner-local"
   ```
3. **Ollama-Compatible Tools**:
   ```powershell
   $env:OLLAMA_HOST = "http://127.0.0.1:8080"
   ```
4. **OpenCode (Desktop & CLI)**:
   Configure `%USERPROFILE%\.config\opencode\opencode.json` with `@ai-sdk/openai-compatible` (LLMtuner automatically keeps `provider.llmtuner.options.baseURL` synced to the active bound port):
   ```json
   {
     "$schema": "https://opencode.ai/config.json",
     "provider": {
       "llmtuner": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "LLMtuner Local",
         "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "LLMtuner-local" },
         "models": {
           "gemma-4-e2b": { "name": "Gemma 4 E2B (Fast)", "limit": { "context": 16384, "output": 4096 } },
           "default": { "name": "LLMtuner Active (Auto)", "limit": { "context": 16384, "output": 4096 } }
         }
       }
     }
   }
   ```
   Use `llmtuner/gemma-4-e2b` for fast prompt prefill (~140–252 tok/s) on multi-thousand-token agentic prompts.
5. **Python Zero-Dependency Client & Native CLI**:
   ```powershell
   python llmtuner_harness.py
   .\LLMtuner.exe run "Write a lock-free C11 SPSC ring buffer"
   .\LLMtuner.exe models
   .\LLMtuner.exe bench
   .\LLMtuner.exe status
   ```

---

## 6. Repository Structure

```text
├── src/
│   ├── main.rs          # CLI entrypoint & root directory detection
│   ├── engine.rs        # Model discovery, llama-server lifecycle, MTP/NGram pairing
│   ├── gateway.rs       # Axum HTTP server (OpenAI, Anthropic, Ollama, HUD APIs)
│   ├── profiles.rs      # Per-machine auto-tuner & optimal_profiles.json manager
│   ├── simd_bench.rs    # CPUID, memory bandwidth, and FP32/INT8 roofline probe
│   ├── win_tuner.rs     # Win32 process priority, EcoQoS bypass, and Job Object guard
│   └── ui.html          # Embedded single-file Web HUD
├── scripts/
│   ├── download_models.py        # Multi-stream HuggingFace GGUF downloader
│   ├── fast_download.py          # Parallel range-request downloader helper
│   ├── benchmark_all.py          # Full multi-setting benchmark suite
│   └── build_portable_package.py # Portable Windows zip packager
├── benchmarks/
│   └── benchmark_results.json    # Reference 36-run benchmark dataset
├── profiles/
│   └── optimal_profiles.json     # Saved hardware-tuned profiles
├── MODELS_AND_BENCHMARKS.md      # Full benchmark tables & HuggingFace links
├── llmtuner_harness.py             # Zero-dependency Python client
├── download-models.bat           # Interactive Windows model downloader
├── autotune-models.bat           # One-click auto-tune launcher
├── start-llmtuner.bat              # Server & HUD launcher
└── harness-env.ps1               # PowerShell environment setup for harnesses
```

---

## 7. Recent Changes

- **SSE Streaming Reliability (`src/gateway.rs`)**:
  - Added 5-second `: keepalive` SSE comments during long prompt prefill so HTTP clients (OpenCode/Bun/undici) do not time out before the first token.
  - Fixed chunked HTTP trailer parsing in `open_backend_sse_lines` to consume trailing line endings safely via `read_line`.
  - Guaranteed a `finish_reason: "stop"` chunk and `data: [DONE]` terminator if the backend stream ends early, preventing `OpenAI Chat stream ended without finish_reason` errors.
  - Mapped `max_completion_tokens` to `max_tokens` when `max_tokens` is omitted.
- **Unified KV Cache & Multi-Slot Reuse (`src/engine.rs`)**:
  - Switched `llama-server` from `-np 1` to `-np 2 -kvu --cache-reuse 256` so background requests (such as OpenCode title generation) do not evict the primary session's cached prompt prefix.
- **Automatic OpenCode Endpoint Sync (`src/main.rs`)**:
  - Syncs `provider.llmtuner.options.baseURL` in `%USERPROFILE%\.config\opencode\opencode.json` to the active gateway port on startup, preventing `ECONNREFUSED` on port fallback.
