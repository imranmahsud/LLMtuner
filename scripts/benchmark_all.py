import json
import os
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8080"

# Standardized ~170-token engineering prompt with deterministic structure & code
# to measure apples-to-apples Read TPS (prefill) and Write TPS (decode + MTP/NGram)
BENCH_PROMPT = (
    "You are benchmarking local C systems code generation. "
    "Write a self-contained C11 lock-free single-producer single-consumer (SPSC) ring buffer "
    "header implementation using <stdatomic.h> and <stdint.h> with capacity 256 (power-of-two mask), "
    "explicit memory_order_acquire and memory_order_release barriers, cache-line alignment (64 bytes) "
    "between head and tail indices to prevent false sharing, plus push, pop, size, and is_empty "
    "inline functions. Output clean C11 code only without markdown prose."
)

WARMUP_PROMPT = "Write a 1-line C macro MIN(a,b). Code only."

MODELS_ORDER = [
    "qwen3.5-2b",
    "lfm3-1.7b",
    "ministral-3-3b",
    "phi4-mini-reasoning",
    "qwen3.5-4b",
    "gemma-4-e2b",
    "gemma-4-e4b",
    "lfm2.5-8b-a1b",
    "qwen4-35b-a3b",
]


def api_get(path):
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def api_post(path, payload, timeout=180):
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(max_wait=120):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_wait:
        st = api_get("/api/status")
        state = st["telemetry"]["state"]
        if state == "READY":
            return st
        if state == "ERROR":
            raise RuntimeError(f"Engine error: {st['telemetry'].get('last_error')}")
        time.sleep(0.4)
    raise RuntimeError("Timed out waiting for READY")


def run_one_setting(model_id, label, cfg_patch, max_tokens=128):
    patch = {"model_id": model_id, "ctx_size": 8192}
    patch.update(cfg_patch)
    api_post("/api/config", patch, timeout=30)
    time.sleep(0.5)
    st = wait_ready(120)

    # Check if Vulkan auto-fell-back to AVX2
    actual_backend = st["config"]["backend"]
    if cfg_patch.get("backend") == "vulkan" and actual_backend != "vulkan":
        return {
            "setting": label,
            "read_tps": 0.0,
            "write_tps": 0.0,
            "draft_accept_pct": 0.0,
            "mean_accept_len": 1.0,
            "note": "Fallback to AVX2",
        }

    # Quick 16-token warmup to fault weights into RAM/VRAM cache
    api_post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": WARMUP_PROMPT}],
            "max_tokens": 16,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        },
        timeout=120,
    )

    # Measured run (unique nonce suffix avoids KV prefix cache hit so full prefill READ TPS is measured!)
    nonce = f"\n/* bench_run_id: {model_id}_{label}_{int(time.time()*1000)} */"
    res = api_post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": BENCH_PROMPT + nonce}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        },
        timeout=180,
    )

    tm = res.get("timings", {})
    read_tps = round(tm.get("prompt_per_second", 0.0), 1)
    write_tps = round(tm.get("predicted_per_second", 0.0), 1)
    dn = tm.get("draft_n", 0)
    da = tm.get("draft_n_accepted", 0)
    pn = tm.get("predicted_n", max_tokens)
    acc_pct = round((da / dn) * 100.0, 1) if dn > 0 else 0.0
    steps = max(1, pn - da)
    mean_len = round(pn / steps, 2) if dn > 0 else 1.0
    st_after = api_get("/api/status")
    free_ram = st_after["memory"]["os_free_gib"]

    row = {
        "setting": label,
        "chip_badge": st_after["telemetry"]["active_chip_badge"],
        "read_tps": read_tps,
        "write_tps": write_tps,
        "prompt_tokens": tm.get("prompt_n", 0),
        "gen_tokens": pn,
        "draft_accepted": da,
        "draft_total": dn,
        "draft_accept_pct": acc_pct,
        "mean_accept_len": mean_len,
        "free_ram_gib": free_ram,
    }
    print(
        f"  [{model_id:<19}] {label:<28} | READ: {read_tps:>6.1f} tok/s | WRITE: {write_tps:>5.1f} tok/s | Spec: {mean_len:.2f}x ({acc_pct:>4.1f}%) | FreeRAM: {free_ram:.1f} GiB",
        flush=True,
    )
    return row


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    st0 = wait_ready()
    models_map = {m["id"]: m for m in st0["models"] if m["ready"]}
    hw = st0["hardware"]
    phys = hw["physical_cores"]
    logi = hw["logical_threads"]

    print("========================================================================================")
    print(f"  LLMtuner Master Benchmark Suite on {hw['cpu_arch']} ({phys}C/{logi}T)")
    print(f"  Ready Models Found: {len(models_map)}")
    print("========================================================================================", flush=True)

    all_results = []

    for mid in MODELS_ORDER:
        if mid not in models_map:
            print(f"[SKIP] {mid} not ready", flush=True)
            continue
        m = models_map[mid]
        spec_mode = "mtp3" if m["supports_native_mtp"] else "ngram"
        spec_label = "AVX2 6C/12T + Native MTP" if m["supports_native_mtp"] else "AVX2 6C/12T + NGram Spec"
        gen_len = 96 if mid == "qwen4-35b-a3b" else 128

        settings = [
            (
                "AVX2 6C/12T (Spec OFF)",
                {"backend": "avx2", "threads_decode": phys, "threads_batch": logi, "mtp_mode": "off"},
            ),
            (
                spec_label,
                {"backend": "avx2", "threads_decode": phys, "threads_batch": logi, "mtp_mode": spec_mode},
            ),
            (
                f"AVX2 {logi}T/{logi}T (All SMT)",
                {"backend": "avx2", "threads_decode": logi, "threads_batch": logi, "mtp_mode": "off"},
            ),
            (
                "Vega 7 Vulkan GPU",
                {"backend": "vulkan", "threads_decode": phys, "threads_batch": logi, "mtp_mode": "off"},
            ),
        ]

        model_rows = []
        for s_label, s_patch in settings:
            try:
                row = run_one_setting(mid, s_label, s_patch, max_tokens=gen_len)
                model_rows.append(row)
            except Exception as e:
                print(f"  [ERR] {mid} / {s_label}: {e}", flush=True)
                model_rows.append({"setting": s_label, "read_tps": 0.0, "write_tps": 0.0, "error": str(e)})

        best = max(model_rows, key=lambda r: r.get("write_tps", 0.0))
        all_results.append(
            {
                "id": mid,
                "name": m["name"],
                "size_gib": m["size_gib"],
                "active_params": m["active_params"],
                "arch_badge": m["arch_badge"],
                "supports_native_mtp": m["supports_native_mtp"],
                "download_urls": m.get("download_urls", []),
                "download_cmd": m.get("download_cmd", ""),
                "best_setting": best.get("setting", ""),
                "best_read_tps": max(r.get("read_tps", 0.0) for r in model_rows),
                "best_write_tps": best.get("write_tps", 0.0),
                "runs": model_rows,
            }
        )

    # Restore flagship Qwen4-35B-A3B at optimal AVX2 6C/12T + MTP3 when done
    if "qwen4-35b-a3b" in models_map:
        api_post(
            "/api/config",
            {
                "model_id": "qwen4-35b-a3b",
                "backend": "avx2",
                "mtp_mode": "mtp3",
                "threads_decode": phys,
                "threads_batch": logi,
                "ctx_size": 16384,
            },
        )
        wait_ready()

    out_json = os.path.join(out_dir, "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "hardware": hw,
                "benchmarked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "models": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full benchmark matrix -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
