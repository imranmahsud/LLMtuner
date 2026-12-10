# LLMtuner — Model Benchmark Matrix & Direct Download Links

**Reference Benchmark Hardware**: `AMD Ryzen 5 PRO 5650U with Radeon Graphics` (`6C/12T`, `353.3 GFLOPS` FP32 FMA, `29.16 GB/s` DDR4-3200 Read, `AMD Radeon Vega 7 UMA Vulkan 1.3`).

## 1. Master Peak Speed Summary (Sorted by Size / Tier)

| Model | Size (GiB) | Active Params | Best Setting on Ryzen 5650U | Peak Read (tok/s) | Peak Write (tok/s) | One-Line CLI Download |
|---|---:|---|---|---:|---:|---|
| **Qwen3.5-2B** | 1.25 | `2.0B` | `AVX2 6C/12T + NGram Spec` | **123.3** | **23.1** | `download-models.bat qwen3.5-2b` |
| **LFM3-1.7B** | 1.72 | `1.7B` | `Vega 7 Vulkan GPU` | **99.9** | **19.9** | `download-models.bat lfm3-1.7b` |
| **Ministral-3-3B** | 2.04 | `3.0B` | `AVX2 6C/12T (Spec OFF)` | **52.3** | **12.4** | `download-models.bat ministral-3-3b` |
| **Phi-4-Mini-R** | 2.32 | `3.8B` | `AVX2 6C/12T (Spec OFF)` | **56.3** | **13.1** | `download-models.bat phi4-mini-reasoning` |
| **Qwen3.5-4B** | 2.52 | `4.2B` | `AVX2 6C/12T (Spec OFF)` | **48.7** | **11.1** | `download-models.bat qwen3.5-4b` |
| **Gemma-4-E2B-IT** | 2.98 | `2.0B` | `AVX2 6C/12T + Native MTP` | **278.9** | **21.5** | `download-models.bat gemma-4-e2b` |
| **Gemma-4-E4B-IT** | 4.73 | `4.0B` | `AVX2 6C/12T + Native MTP` | **73.9** | **12.7** | `download-models.bat gemma-4-e4b` |
| **LFM2.5-8B-A1B** | 4.80 | `1.0B / 8.5B` | `AVX2 6C/12T (Spec OFF)` | **96.0** | **30.1** | `download-models.bat lfm2.5-8b-a1b` |
| **Qwen4-35B-A3B** | 16.42 | `3.0B / 35B` | `AVX2 6C/12T (Spec OFF)` | **30.6** | **9.3** | `download-models.bat qwen4-35b-a3b` |

---

## 2. Full Multi-Setting Benchmark Breakdown (Read & Write tok/s)

### Qwen3.5-2B (`qwen3.5-2b`) — 1.25 GiB (`2.0B Ultra-Fast Hybrid`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **123.3** | **22.6** | `1.00x` (Off) | 13.0 |
| `AVX2 6C/12T + NGram Spec` | **100.9** | **23.1** | `1.00x` (Off) | 13.0 |
| `AVX2 12T/12T (All SMT)` | **111.9** | **20.6** | `1.00x` (Off) | 13.0 |
| `Vega 7 Vulkan GPU` | **106.9** | **19.6** | `1.00x` (Off) | 14.1 |

**Direct HuggingFace Download Links** (place into `models\qwen3.5-2b\` or run `download-models.bat qwen3.5-2b`):
1. [Qwen3.5-2B-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-Q4_K_XL.gguf)

### LFM3-1.7B (`lfm3-1.7b`) — 1.72 GiB (`1.7B Q8_0 Instant`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **68.9** | **18.8** | `1.00x` (Off) | 13.2 |
| `AVX2 6C/12T + NGram Spec` | **71.1** | **18.4** | `1.00x` (Off) | 13.2 |
| `AVX2 12T/12T (All SMT)` | **67.6** | **16.9** | `1.00x` (Off) | 13.1 |
| `Vega 7 Vulkan GPU` | **99.9** | **19.9** | `1.00x` (Off) | 14.6 |

**Direct HuggingFace Download Links** (place into `models\lfm3-1.7b\` or run `download-models.bat lfm3-1.7b`):
1. [LFM3-1.7B-Q8_0.gguf](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf)

### Ministral-3-3B (`ministral-3-3b`) — 2.04 GiB (`3.0B Fast Agentic Instruct`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **44.1** | **12.4** | `1.00x` (Off) | 11.5 |
| `AVX2 6C/12T + NGram Spec` | **42.5** | **12.3** | `1.00x` (Off) | 11.5 |
| `AVX2 12T/12T (All SMT)` | **43.9** | **11.4** | `1.00x` (Off) | 11.3 |
| `Vega 7 Vulkan GPU` | **52.3** | **11.8** | `1.00x` (Off) | 14.5 |

**Direct HuggingFace Download Links** (place into `models\ministral-3-3b\` or run `download-models.bat ministral-3-3b`):
1. [Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf)

### Phi-4-Mini-R (`phi4-mini-reasoning`) — 2.32 GiB (`3.8B Math/Logic Specialist`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **56.3** | **13.1** | `1.00x` (Off) | 10.8 |
| `AVX2 6C/12T + NGram Spec` | **55.3** | **13.0** | `1.00x` (Off) | 10.8 |
| `AVX2 12T/12T (All SMT)` | **54.6** | **12.2** | `1.00x` (Off) | 10.8 |
| `Vega 7 Vulkan GPU` | **50.8** | **12.2** | `1.00x` (Off) | 14.3 |

**Direct HuggingFace Download Links** (place into `models\phi4-mini-reasoning\` or run `download-models.bat phi4-mini-reasoning`):
1. [Phi-4-mini-reasoning-Q4_K_M.gguf](https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf)

### Qwen3.5-4B (`qwen3.5-4b`) — 2.52 GiB (`Qwen3.5 4B Hybrid`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **48.5** | **11.1** | `1.00x` (Off) | 10.6 |
| `AVX2 6C/12T + NGram Spec` | **47.8** | **11.0** | `1.00x` (Off) | 10.7 |
| `AVX2 12T/12T (All SMT)` | **48.2** | **10.2** | `1.00x` (Off) | 10.7 |
| `Vega 7 Vulkan GPU` | **48.7** | **9.7** | `1.00x` (Off) | 14.1 |

**Direct HuggingFace Download Links** (place into `models\qwen3.5-4b\` or run `download-models.bat qwen3.5-4b`):
1. [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf)

### Gemma-4-E2B-IT (`gemma-4-e2b`) — 2.98 GiB (`Gemma 4 E2B • Fast + MTP`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **249.4** | **18.7** | `1.00x` (Off) | 12.4 |
| `AVX2 6C/12T + Native MTP` | **278.9** | **21.5** | `3.05x` (`52.8%`) | 11.6 |
| `AVX2 12T/12T (All SMT)` | **253.9** | **16.1** | `1.00x` (Off) | 12.4 |
| `Vega 7 Vulkan GPU` | **97.8** | **17.2** | `1.00x` (Off) | 13.1 |

**Direct HuggingFace Download Links** (place into `models\gemma-4-e2b\` or run `download-models.bat gemma-4-e2b`):
1. [gemma-4-E2B-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf)
2. [mtp-gemma-4-E2B-it-Q8_0.gguf](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf)

### Gemma-4-E4B-IT (`gemma-4-e4b`) — 4.73 GiB (`Gemma 4 E4B • High-Accuracy + MTP`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **72.1** | **10.2** | `1.00x` (Off) | 9.8 |
| `AVX2 6C/12T + Native MTP` | **73.9** | **12.7** | `2.98x` (`53.8%`) | 9.2 |
| `AVX2 12T/12T (All SMT)` | **69.2** | **9.0** | `1.00x` (Off) | 9.8 |
| `Vega 7 Vulkan GPU` | **73.8** | **9.5** | `1.00x` (Off) | 12.5 |

**Direct HuggingFace Download Links** (place into `models\gemma-4-e4b\` or run `download-models.bat gemma-4-e4b`):
1. [gemma-4-E4B-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf)
2. [mtp-gemma-4-E4B-it-Q8_0.gguf](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf)

### LFM2.5-8B-A1B (`lfm2.5-8b-a1b`) — 4.80 GiB (`MoE 1B Active • Ultra-Fast Decode`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **95.3** | **30.1** | `1.00x` (Off) | 6.6 |
| `AVX2 6C/12T + NGram Spec` | **87.9** | **26.0** | `1.04x` (`10.0%`) | 6.5 |
| `AVX2 12T/12T (All SMT)` | **96.0** | **26.6** | `1.00x` (Off) | 6.6 |
| `Vega 7 Vulkan GPU` | **46.5** | **26.4** | `1.00x` (Off) | 14.8 |

**Direct HuggingFace Download Links** (place into `models\lfm2.5-8b-a1b\` or run `download-models.bat lfm2.5-8b-a1b`):
1. [LFM2.5-8B-A1B-Q4_K_M.gguf](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf)

### Qwen4-35B-A3B (`qwen4-35b-a3b`) — 16.42 GiB (`35B MoE • Flagship Code & Reasoning`)

| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |
|---|---:|---:|---|---:|
| `AVX2 6C/12T (Spec OFF)` | **29.8** | **9.3** | `1.00x` (Off) | 6.3 |
| `AVX2 6C/12T + Native MTP` | **28.0** | **9.3** | `3.02x` (`69.9%`) | 4.5 |
| `AVX2 12T/12T (All SMT)` | **30.6** | **8.6** | `1.00x` (Off) | 6.2 |
| `Vega 7 Vulkan GPU` | **15.9** | **3.7** | `1.00x` (Off) | 9.6 |

**Direct HuggingFace Download Links** (place into `models\qwen4-35b-a3b\` or run `download-models.bat qwen4-35b-a3b`):
1. [Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf)
2. [Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf) *(rename to `Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` or use `download-models.bat qwen4-35b-a3b` which handles it automatically)*
3. [dflash-Qwen4-35B-A3B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf)

---

## 3. Quick Setup on Another Windows PC

1. Extract `LLMtuner-Portable-Win64.zip` to any folder (e.g. `C:\LLMtuner`).
2. Download models automatically at multi-stream speed:
   ```bat
   download-models.bat list
   download-models.bat small-pack
   download-models.bat qwen4-35b-a3b
   ```
   *(Or click any direct `.gguf` link above / inside `http://127.0.0.1:8080/hud` -> `Models` button and drop into `models\<model-id>\`).*
3. Double-click `start-llmtuner.bat` to start the native server (`http://127.0.0.1:8080/hud`) and universal harness gateway (`OpenAI` + `Anthropic/Claude Code` + `Ollama`).
