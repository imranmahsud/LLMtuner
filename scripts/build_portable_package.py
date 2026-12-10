import json
import os
import shutil
import zipfile


def generate_models_and_benchmarks_md(bench_data):
    hw = bench_data["hardware"]
    models = bench_data["models"]

    lines = [
        "# LLMtuner — Model Benchmark Matrix & Direct Download Links",
        "",
        f"**Reference Benchmark Hardware**: `{hw['cpu_arch']}` (`{hw['physical_cores']}C/{hw['logical_threads']}T`, `{hw['fp32_fma_gflops']} GFLOPS` FP32 FMA, `{hw['ddr4_read_gbps']} GB/s` DDR4-3200 Read, `AMD Radeon Vega 7 UMA Vulkan 1.3`).",
        "",
        "## 1. Master Peak Speed Summary (Sorted by Size / Tier)",
        "",
        "| Model | Size (GiB) | Active Params | Best Setting on Ryzen 5650U | Peak Read (tok/s) | Peak Write (tok/s) | One-Line CLI Download |",
        "|---|---:|---|---|---:|---:|---|",
    ]

    for m in models:
        lines.append(
            f"| **{m['name']}** | {m['size_gib']:.2f} | `{m['active_params']}` | `{m['best_setting']}` | **{m['best_read_tps']:.1f}** | **{m['best_write_tps']:.1f}** | `{m['download_cmd']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Full Multi-Setting Benchmark Breakdown (Read & Write tok/s)",
            "",
        ]
    )

    for m in models:
        lines.append(f"### {m['name']} (`{m['id']}`) — {m['size_gib']:.2f} GiB (`{m['arch_badge']}`)")
        lines.append("")
        lines.append("| Hardware / Inference Setting | Read Speed (tok/s) | Write Speed (tok/s) | Speculative Gain / Acceptance | Free OS RAM (GiB) |")
        lines.append("|---|---:|---:|---|---:|")
        for r in m["runs"]:
            if r.get("error"):
                lines.append(f"| `{r['setting']}` | - | - | Error: {r['error']} | - |")
                continue
            spec_str = (
                f"`{r.get('mean_accept_len', 1.0):.2f}x` (`{r.get('draft_accept_pct', 0.0):.1f}%`)"
                if r.get("draft_total", 0) > 0
                else "`1.00x` (Off)"
            )
            lines.append(
                f"| `{r['setting']}` | **{r['read_tps']:.1f}** | **{r['write_tps']:.1f}** | {spec_str} | {r.get('free_ram_gib', 0.0):.1f} |"
            )
        lines.append("")
        lines.append("**Direct HuggingFace Download Links** (place into `models\\" + m["id"] + "\\` or run `" + m["download_cmd"] + "`):")
        for idx, u in enumerate(m.get("download_urls", []), 1):
            fname = u.split("/")[-1]
            note = ""
            if m["id"] == "qwen4-35b-a3b" and "AD-IQ2-Quality-v3-00002" in fname:
                note = " *(rename to `Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` or use `download-models.bat qwen4-35b-a3b` which handles it automatically)*"
            lines.append(f"{idx}. [{fname}]({u}){note}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Quick Setup on Another Windows PC",
            "",
            "1. Extract `LLMtuner-Portable-Win64.zip` to any folder (e.g. `C:\\LLMtuner`).",
            "2. Download models automatically at multi-stream speed:",
            "   ```bat",
            "   download-models.bat list",
            "   download-models.bat small-pack",
            "   download-models.bat qwen4-35b-a3b",
            "   ```",
            "   *(Or click any direct `.gguf` link above / inside `http://127.0.0.1:8080/hud` -> `Models` button and drop into `models\\<model-id>\\`).*",
            "3. Double-click `start-llmtuner.bat` to start the native server (`http://127.0.0.1:8080/hud`) and universal harness gateway (`OpenAI` + `Anthropic/Claude Code` + `Ollama`).",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bench_json = os.path.join(root, "benchmarks", "benchmark_results.json")
    with open(bench_json, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    md_text = generate_models_and_benchmarks_md(bench_data)
    md_root_path = os.path.join(root, "MODELS_AND_BENCHMARKS.md")
    with open(md_root_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    dist_root = os.path.join(root, "dist")
    pkg_dir = os.path.join(dist_root, "LLMtuner-Portable")
    if os.path.exists(pkg_dir):
        shutil.rmtree(pkg_dir)
    os.makedirs(pkg_dir, exist_ok=True)

    # Copy top-level executables, scripts, and docs (NO models!)
    top_files = [
        "LLMtuner.exe",
        "start-llmtuner.bat",
        "download-models.bat",
        "autotune-models.bat",
        "harness-env.ps1",
        "llmtuner_harness.py",
        "README.md",
        "MODELS_AND_BENCHMARKS.md",
    ]
    for tf in top_files:
        src = os.path.join(root, tf)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(pkg_dir, tf))

    # Copy pre-seeded optimal profiles & reference benchmark JSON
    for subdir, fn in (
        ("profiles", "optimal_profiles.json"),
        ("benchmarks", "benchmark_results.json"),
    ):
        src_p = os.path.join(root, subdir, fn)
        if os.path.exists(src_p):
            os.makedirs(os.path.join(pkg_dir, subdir), exist_ok=True)
            shutil.copy2(src_p, os.path.join(pkg_dir, subdir, fn))

    # Copy scripts/download_models.py
    os.makedirs(os.path.join(pkg_dir, "scripts"), exist_ok=True)
    shutil.copy2(
        os.path.join(root, "scripts", "download_models.py"),
        os.path.join(pkg_dir, "scripts", "download_models.py"),
    )
    shutil.copy2(
        os.path.join(root, "scripts", "benchmark_all.py"),
        os.path.join(pkg_dir, "scripts", "benchmark_all.py"),
    )

    # Copy C/AVX2 & Vulkan runtime binaries (excluding bulky unused debug/dev files if any)
    for backend in ("cpu", "vulkan"):
        src_b = os.path.join(root, "engine", backend)
        dst_b = os.path.join(pkg_dir, "engine", backend)
        os.makedirs(dst_b, exist_ok=True)
        for fn in os.listdir(src_b):
            low = fn.lower()
            if low.endswith(".dll") or low in ("llama-server.exe", "llama-bench.exe", "llama-cli.exe"):
                shutil.copy2(os.path.join(src_b, fn), os.path.join(dst_b, fn))

    # Create empty models/ placeholder (zero model files copied!)
    models_placeholder = os.path.join(pkg_dir, "models")
    os.makedirs(models_placeholder, exist_ok=True)
    with open(os.path.join(models_placeholder, "README_MODELS.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Drop any .gguf model file or subfolder here, OR run download-models.bat from the main folder.\n"
            "See MODELS_AND_BENCHMARKS.md for direct HuggingFace download URLs and benchmarked speeds.\n"
        )

    # Create clean ZIP archive
    zip_path = os.path.join(dist_root, "LLMtuner-Portable-Win64.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, _, filenames in os.walk(pkg_dir):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                arcname = os.path.join("LLMtuner-Portable", os.path.relpath(full_p, pkg_dir))
                zf.write(full_p, arcname)

    sz_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"PORTABLE PACKAGE CREATED: {zip_path} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
