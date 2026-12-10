@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

REM Fast path: use 24-stream parallel Python downloader if Python 3 is installed
where python >nul 2>&1
if %errorlevel% equ 0 (
    python -c "import sys; sys.exit(0 if sys.version_info[0]>=3 else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        python "%~dp0scripts\download_models.py" %*
        goto :end
    )
)
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%~dp0scripts\download_models.py" %*
    goto :end
)
where py >nul 2>&1
if %errorlevel% equ 0 (
    py -3 "%~dp0scripts\download_models.py" %*
    goto :end
)

REM Zero-dependency fallback: built-in Windows 10/11 curl.exe with resume (-C -)
set CHOICE=%~1
if "%CHOICE%"=="" (
    echo ======================================================================
    echo   LLMtuner Zero-Dependency Model Downloader ^(Windows curl.exe Mode^)
    echo ======================================================================
    echo   1 / qwen3.5-2b          : Qwen3.5-2B UD-Q4_K_XL ^(1.25 GiB^)
    echo   2 / lfm3-1.7b           : LiquidAI LFM3-1.7B Q8_0 ^(1.72 GiB^)
    echo   3 / ministral-3-3b      : Ministral-3-3B-Instruct ^(2.04 GiB^)
    echo   4 / phi4-mini-reasoning : Microsoft Phi-4-Mini-Reasoning ^(2.32 GiB^)
    echo   5 / qwen3.5-4b          : Qwen3.5-4B Q4_K_M ^(2.52 GiB^)
    echo   6 / gemma-4-e2b         : Google Gemma-4-E2B-IT + MTP ^(2.98 GiB^)
    echo   7 / gemma-4-e4b         : Google Gemma-4-E4B-IT + MTP ^(4.73 GiB^)
    echo   8 / lfm2.5-8b-a1b       : LiquidAI LFM2.5-8B-A1B MoE ^(4.80 GiB^)
    echo   9 / qwen4-35b-a3b       : Qwen4-35B-A3B + 2-Bit PLE + MTP ^(16.64 GiB^)
    echo   small-pack              : Download 1, 3, 6, 7 ^(Recommended Pack^)
    echo   all-small               : Download 1 through 8 ^(All Compact Models^)
    echo ======================================================================
    set /p CHOICE="Enter number or ID to download: "
)

if /I "%CHOICE%"=="1" set CHOICE=qwen3.5-2b
if /I "%CHOICE%"=="2" set CHOICE=lfm3-1.7b
if /I "%CHOICE%"=="3" set CHOICE=ministral-3-3b
if /I "%CHOICE%"=="4" set CHOICE=phi4-mini-reasoning
if /I "%CHOICE%"=="5" set CHOICE=qwen3.5-4b
if /I "%CHOICE%"=="6" set CHOICE=gemma-4-e2b
if /I "%CHOICE%"=="7" set CHOICE=gemma-4-e4b
if /I "%CHOICE%"=="8" set CHOICE=lfm2.5-8b-a1b
if /I "%CHOICE%"=="9" set CHOICE=qwen4-35b-a3b

if /I "%CHOICE%"=="small-pack" (
    call :dl_qwen35_2b
    call :dl_ministral3
    call :dl_gemma4_e2b
    call :dl_gemma4_e4b
    goto :end
)
if /I "%CHOICE%"=="all-small" (
    call :dl_qwen35_2b
    call :dl_lfm3
    call :dl_ministral3
    call :dl_phi4
    call :dl_qwen35_4b
    call :dl_gemma4_e2b
    call :dl_gemma4_e4b
    call :dl_lfm25
    goto :end
)
if /I "%CHOICE%"=="qwen3.5-2b" ( call :dl_qwen35_2b & goto :end )
if /I "%CHOICE%"=="lfm3-1.7b" ( call :dl_lfm3 & goto :end )
if /I "%CHOICE%"=="ministral-3-3b" ( call :dl_ministral3 & goto :end )
if /I "%CHOICE%"=="phi4-mini-reasoning" ( call :dl_phi4 & goto :end )
if /I "%CHOICE%"=="qwen3.5-4b" ( call :dl_qwen35_4b & goto :end )
if /I "%CHOICE%"=="gemma-4-e2b" ( call :dl_gemma4_e2b & goto :end )
if /I "%CHOICE%"=="gemma-4-e4b" ( call :dl_gemma4_e4b & goto :end )
if /I "%CHOICE%"=="lfm2.5-8b-a1b" ( call :dl_lfm25 & goto :end )
if /I "%CHOICE%"=="qwen4-35b-a3b" ( call :dl_qwen4 & goto :end )

echo Unknown selection: %CHOICE%
goto :end

:dl_qwen35_2b
if not exist "models\qwen3.5-2b" mkdir "models\qwen3.5-2b"
curl.exe -L -C - --retry 5 -o "models\qwen3.5-2b\Qwen3.5-2B-UD-Q4_K_XL.gguf" "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-Q4_K_XL.gguf"
exit /b 0

:dl_lfm3
if not exist "models\lfm3-1.7b" mkdir "models\lfm3-1.7b"
curl.exe -L -C - --retry 5 -o "models\lfm3-1.7b\LFM3-1.7B-Q8_0.gguf" "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf"
exit /b 0

:dl_ministral3
if not exist "models\ministral-3-3b" mkdir "models\ministral-3-3b"
curl.exe -L -C - --retry 5 -o "models\ministral-3-3b\Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf" "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf"
exit /b 0

:dl_phi4
if not exist "models\phi4-mini-reasoning" mkdir "models\phi4-mini-reasoning"
curl.exe -L -C - --retry 5 -o "models\phi4-mini-reasoning\Phi-4-mini-reasoning-Q4_K_M.gguf" "https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf"
exit /b 0

:dl_qwen35_4b
if not exist "models\qwen3.5-4b" mkdir "models\qwen3.5-4b"
curl.exe -L -C - --retry 5 -o "models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf" "https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
exit /b 0

:dl_gemma4_e2b
if not exist "models\gemma-4-e2b" mkdir "models\gemma-4-e2b"
curl.exe -L -C - --retry 5 -o "models\gemma-4-e2b\mtp-gemma-4-E2B-it-Q8_0.gguf" "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf"
curl.exe -L -C - --retry 5 -o "models\gemma-4-e2b\gemma-4-E2B-it-Q4_K_M.gguf" "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"
exit /b 0

:dl_gemma4_e4b
if not exist "models\gemma-4-e4b" mkdir "models\gemma-4-e4b"
curl.exe -L -C - --retry 5 -o "models\gemma-4-e4b\mtp-gemma-4-E4B-it-Q8_0.gguf" "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf"
curl.exe -L -C - --retry 5 -o "models\gemma-4-e4b\gemma-4-E4B-it-Q4_K_M.gguf" "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
exit /b 0

:dl_lfm25
if not exist "models\lfm2.5-8b-a1b" mkdir "models\lfm2.5-8b-a1b"
curl.exe -L -C - --retry 5 -o "models\lfm2.5-8b-a1b\LFM2.5-8B-A1B-Q4_K_M.gguf" "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf"
exit /b 0

:dl_qwen4
if not exist "models\qwen4-35b-a3b" mkdir "models\qwen4-35b-a3b"
curl.exe -L -C - --retry 5 -o "models\qwen4-35b-a3b\dflash-Qwen4-35B-A3B-Q4_K_M.gguf" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
curl.exe -L -C - --retry 5 -o "models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf"
curl.exe -L -C - --retry 5 -o "models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
exit /b 0

:end
if "%~1"=="" pause
