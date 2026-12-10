import http.client
import json
import os
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

CHUNK_SIZE = 8 * 1024 * 1024
WORKERS = 24

CATALOG = {
    "qwen3.5-2b": {
        "title": "Qwen3.5-2B (UD-Q4_K_XL • 1.25 GiB • Ultra-Fast Hybrid)",
        "subdir": "qwen3.5-2b",
        "files": [
            {
                "name": "Qwen3.5-2B-UD-Q4_K_XL.gguf",
                "url": "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-Q4_K_XL.gguf",
            }
        ],
    },
    "ministral-3-3b": {
        "title": "Ministral-3-3B-Instruct-2512 (UD-Q4_K_XL • 2.04 GiB • Fast Instruct/JSON)",
        "subdir": "ministral-3-3b",
        "files": [
            {
                "name": "Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf",
                "url": "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf",
            }
        ],
    },
    "gemma-4-e2b": {
        "title": "Google Gemma-4-E2B-IT + Native MTP Drafter (Q4_K_M • 2.98 GiB)",
        "subdir": "gemma-4-e2b",
        "files": [
            {
                "name": "mtp-gemma-4-E2B-it-Q8_0.gguf",
                "url": "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf",
            },
            {
                "name": "gemma-4-E2B-it-Q4_K_M.gguf",
                "url": "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
            },
        ],
    },
    "gemma-4-e4b": {
        "title": "Google Gemma-4-E4B-IT + Native MTP Drafter (Q4_K_M • 4.73 GiB)",
        "subdir": "gemma-4-e4b",
        "files": [
            {
                "name": "mtp-gemma-4-E4B-it-Q8_0.gguf",
                "url": "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
            },
            {
                "name": "gemma-4-E4B-it-Q4_K_M.gguf",
                "url": "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
            },
        ],
    },
    "qwen3.5-4b": {
        "title": "Qwen3.5-4B (Q4_K_M • 2.52 GiB • Hybrid Reasoning)",
        "subdir": "qwen3.5-4b",
        "files": [
            {
                "name": "Qwen3.5-4B-Q4_K_M.gguf",
                "url": "https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
            }
        ],
    },
    "phi4-mini-reasoning": {
        "title": "Microsoft Phi-4-Mini-Reasoning (Q4_K_M • 2.32 GiB • Math & Logic)",
        "subdir": "phi4-mini-reasoning",
        "files": [
            {
                "name": "Phi-4-mini-reasoning-Q4_K_M.gguf",
                "url": "https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf",
            }
        ],
    },
    "lfm2.5-8b-a1b": {
        "title": "LiquidAI LFM2.5-8B-A1B MoE (Q4_K_M • 4.80 GiB • 1B Active High-TPS)",
        "subdir": "lfm2.5-8b-a1b",
        "files": [
            {
                "name": "LFM2.5-8B-A1B-Q4_K_M.gguf",
                "url": "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf",
            }
        ],
    },
    "lfm3-1.7b": {
        "title": "LiquidAI LFM3-1.7B (Q8_0 • 1.72 GiB • Sub-Latency 8-Bit)",
        "subdir": "lfm3-1.7b",
        "files": [
            {
                "name": "LFM3-1.7B-Q8_0.gguf",
                "url": "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf",
            }
        ],
    },
    "qwen4-35b-a3b": {
        "title": "Qwen4-35B-A3B Flagship MoE + 2-Bit NVMe PLE + MTP (16.64 GiB • 3B Active)",
        "subdir": "qwen4-35b-a3b",
        "files": [
            {
                "name": "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
                "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            },
            {
                "name": "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                "url": "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf",
            },
            {
                "name": "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            },
        ],
    },
}

PACKS = {
    "small-pack": ["qwen3.5-2b", "ministral-3-3b", "gemma-4-e2b", "gemma-4-e4b"],
    "all-small": [
        "qwen3.5-2b",
        "lfm3-1.7b",
        "ministral-3-3b",
        "phi4-mini-reasoning",
        "qwen3.5-4b",
        "gemma-4-e2b",
        "gemma-4-e4b",
        "lfm2.5-8b-a1b",
    ],
    "all": list(CATALOG.keys()),
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_cdn_url(url):
    cur = url
    opener = urllib.request.build_opener(NoRedirect)
    for _ in range(6):
        req = urllib.request.Request(
            cur,
            headers={"User-Agent": "LLMtuner/1.1", "Range": "bytes=0-0"},
        )
        try:
            with opener.open(req, timeout=15) as resp:
                cr = resp.headers.get("Content-Range", "")
                total = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers["Content-Length"])
                return cur, total
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location")
                cur = urllib.parse.urljoin(cur, loc)
                continue
            raise
    raise RuntimeError(f"Too many redirects for {url}")


def write_status(status_path, payload):
    tmp = status_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, status_path)


def download_one_file(item, out_dir, status_path, idx_done, total_files):
    os.makedirs(out_dir, exist_ok=True)
    target_path = os.path.join(out_dir, item["name"])
    meta_path = target_path + ".parts.json"
    cdn_url, total_size = resolve_cdn_url(item["url"])
    parsed = urllib.parse.urlparse(cdn_url)
    host = parsed.netloc
    path_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    if os.path.exists(target_path) and not os.path.exists(meta_path):
        if os.path.getsize(target_path) == total_size:
            print(f"[SKIP] {item['name']} ({total_size / (1024**3):.2f} GiB already verified)", flush=True)
            return

    num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    done_chunks = set()

    if os.path.exists(meta_path) and os.path.exists(target_path) and os.path.getsize(target_path) == total_size:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("total_size") == total_size and meta.get("chunk_size") == CHUNK_SIZE:
                done_chunks = set(meta.get("done", []))
        except Exception:
            done_chunks = set()
    else:
        with open(target_path, "wb") as f:
            f.truncate(total_size)

    pending = [i for i in range(num_chunks) if i not in done_chunks]
    already_bytes = sum(min(CHUNK_SIZE, total_size - i * CHUNK_SIZE) for i in done_chunks)
    lock = threading.Lock()
    file_lock = threading.Lock()
    state = {
        "bytes": already_bytes,
        "t0": time.perf_counter(),
        "session_bytes": 0,
        "last_log": 0.0,
        "host": host,
        "path_query": path_query,
        "url_time": time.perf_counter(),
    }

    tls_local = threading.local()
    ssl_ctx = ssl.create_default_context()

    def refresh_cdn():
        with lock:
            if time.perf_counter() - state["url_time"] < 30:
                return
            new_cdn, _ = resolve_cdn_url(item["url"])
            p = urllib.parse.urlparse(new_cdn)
            state["host"] = p.netloc
            state["path_query"] = p.path + (f"?{p.query}" if p.query else "")
            state["url_time"] = time.perf_counter()

    def get_conn():
        conn = getattr(tls_local, "conn", None)
        cur_host = state["host"]
        if conn is None or getattr(tls_local, "host", None) != cur_host:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            conn = http.client.HTTPSConnection(cur_host, timeout=30, context=ssl_ctx)
            tls_local.conn = conn
            tls_local.host = cur_host
        return conn

    out_fd = os.open(target_path, os.O_RDWR | getattr(os, "O_BINARY", 0))

    def fetch_chunk(cidx):
        start = cidx * CHUNK_SIZE
        end = min(total_size - 1, start + CHUNK_SIZE - 1)
        expected = end - start + 1
        for attempt in range(8):
            try:
                conn = get_conn()
                conn.request(
                    "GET",
                    state["path_query"],
                    headers={
                        "Host": state["host"],
                        "User-Agent": "LLMtuner/1.1",
                        "Range": f"bytes={start}-{end}",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                if resp.status in (401, 403):
                    resp.read()
                    tls_local.conn = None
                    refresh_cdn()
                    continue
                if resp.status not in (200, 206):
                    resp.read()
                    raise RuntimeError(f"HTTP {resp.status}")
                buf = bytearray()
                while len(buf) < expected:
                    part = resp.read(min(262144, expected - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
                if len(buf) != expected:
                    raise RuntimeError(f"Short read {len(buf)} != {expected}")

                with file_lock:
                    os.lseek(out_fd, start, os.SEEK_SET)
                    os.write(out_fd, buf)

                with lock:
                    done_chunks.add(cidx)
                    state["bytes"] += expected
                    state["session_bytes"] += expected
                    now = time.perf_counter()
                    if now - state["last_log"] >= 2.0 or len(done_chunks) == num_chunks:
                        state["last_log"] = now
                        dt = max(0.001, now - state["t0"])
                        spd = (state["session_bytes"] / (1024 * 1024)) / dt
                        pct = (state["bytes"] / total_size) * 100.0
                        rem = (total_size - state["bytes"]) / max(1024.0, spd * 1024 * 1024)
                        with open(meta_path + ".tmp", "w", encoding="utf-8") as mf:
                            json.dump(
                                {
                                    "total_size": total_size,
                                    "chunk_size": CHUNK_SIZE,
                                    "done": sorted(done_chunks),
                                },
                                mf,
                            )
                        os.replace(meta_path + ".tmp", meta_path)
                        write_status(
                            status_path,
                            {
                                "state": "downloading",
                                "current_file": item["name"],
                                "file_bytes": state["bytes"],
                                "file_total": total_size,
                                "file_percent": round(pct, 2),
                                "speed_mbps": round(spd, 2),
                                "eta_seconds": int(rem),
                                "overall_completed_files": idx_done,
                                "overall_total_files": total_files,
                            },
                        )
                        print(
                            f"[{item['name']}] {pct:5.1f}% | {state['bytes']/(1024**3):.2f}/{total_size/(1024**3):.2f} GiB | {spd:.2f} MB/s | ETA {int(rem)}s",
                            flush=True,
                        )
                return
            except Exception as err:
                tls_local.conn = None
                time.sleep(min(5.0, 0.4 * (attempt + 1)))
                if attempt == 7:
                    raise err

    print(f"[START] {item['name']} ({total_size / (1024**3):.2f} GiB)", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = [pool.submit(fetch_chunk, i) for i in pending]
            for fut in as_completed(futs):
                fut.result()
    finally:
        os.close(out_fd)

    if os.path.exists(meta_path):
        os.remove(meta_path)
    print(f"[DONE] {item['name']}", flush=True)


def print_catalog():
    print("Available LLMtuner Models & Packs:")
    print("----------------------------------------------------------------------")
    for k, v in CATALOG.items():
        print(f"  {k:<22} : {v['title']}")
    print("----------------------------------------------------------------------")
    print("Packs:")
    print("  small-pack             : qwen3.5-2b, ministral-3-3b, gemma-4-e2b, gemma-4-e4b")
    print("  all-small              : All 8 compact models (1.25 - 4.80 GiB)")
    print("  all                    : All 9 models including Qwen4-35B-A3B")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_root = os.path.join(root, "models")
    os.makedirs(models_root, exist_ok=True)
    status_path = os.path.join(models_root, "download_status.json")

    args = sys.argv[1:]
    if not args or args[0] in ("list", "--help", "-h"):
        print_catalog()
        if not args:
            print("\nEnter model ID or pack (e.g. small-pack, gemma-4-e4b, qwen4-35b-a3b): ", end="", flush=True)
            choice = sys.stdin.readline().strip()
            if not choice:
                return
            args = [choice]
        else:
            return

    selected_keys = []
    for a in args:
        if a in PACKS:
            for k in PACKS[a]:
                if k not in selected_keys:
                    selected_keys.append(k)
        elif a in CATALOG:
            if a not in selected_keys:
                selected_keys.append(a)
        else:
            print(f"Unknown model/pack: {a}")
            print_catalog()
            sys.exit(1)

    queue = []
    for k in selected_keys:
        entry = CATALOG[k]
        for f in entry["files"]:
            queue.append((os.path.join(models_root, entry["subdir"]), f))

    t0 = time.perf_counter()
    for idx, (out_dir, fitem) in enumerate(queue):
        download_one_file(fitem, out_dir, status_path, idx, len(queue))

    elapsed = time.perf_counter() - t0
    write_status(
        status_path,
        {
            "state": "complete",
            "current_file": "",
            "file_bytes": 0,
            "file_total": 0,
            "file_percent": 100.0,
            "speed_mbps": 0.0,
            "eta_seconds": 0,
            "overall_completed_files": len(queue),
            "overall_total_files": len(queue),
        },
    )
    print(f"ALL SELECTED MODELS READY in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
