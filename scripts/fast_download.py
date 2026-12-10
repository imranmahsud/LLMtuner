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

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB per chunk
WORKERS = 24

FILES = [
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
]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_cdn_url(url):
    cur = url
    opener = urllib.request.build_opener(NoRedirect)
    for _ in range(6):
        req = urllib.request.Request(
            cur,
            headers={"User-Agent": "LLMtuner/1.0", "Range": "bytes=0-0"},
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


def download_file(item, out_dir, status_path, overall_state):
    target_path = os.path.join(out_dir, item["name"])
    meta_path = target_path + ".parts.json"
    cdn_url, total_size = resolve_cdn_url(item["url"])
    parsed = urllib.parse.urlparse(cdn_url)
    host = parsed.netloc
    path_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    if os.path.exists(target_path) and not os.path.exists(meta_path):
        if os.path.getsize(target_path) == total_size:
            print(f"[SKIP] {item['name']} already complete ({total_size / (1024**3):.2f} GiB)", flush=True)
            overall_state["completed_bytes"] += total_size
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
    already_bytes = sum(
        min(CHUNK_SIZE, total_size - i * CHUNK_SIZE) for i in done_chunks
    )
    downloaded_lock = threading.Lock()
    file_lock = threading.Lock()
    state = {
        "bytes": already_bytes,
        "t0": time.perf_counter(),
        "session_bytes": 0,
        "last_log": 0.0,
        "cdn_url": cdn_url,
        "host": host,
        "path_query": path_query,
        "url_time": time.perf_counter(),
    }

    tls_local = threading.local()
    ssl_ctx = ssl.create_default_context()

    def refresh_cdn():
        with downloaded_lock:
            if time.perf_counter() - state["url_time"] < 30:
                return
            new_cdn, _ = resolve_cdn_url(item["url"])
            p = urllib.parse.urlparse(new_cdn)
            state["cdn_url"] = new_cdn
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

    def fetch_one(idx):
        start = idx * CHUNK_SIZE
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
                        "User-Agent": "LLMtuner/1.0",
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

                with downloaded_lock:
                    done_chunks.add(idx)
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
                                "overall_completed_files": overall_state["files_done"],
                                "overall_total_files": len(FILES),
                                "updated_at": time.time(),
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

    print(
        f"[START] {item['name']} ({total_size / (1024**3):.2f} GiB, {len(pending)}/{num_chunks} chunks remaining)",
        flush=True,
    )
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = [pool.submit(fetch_one, idx) for idx in pending]
            for fut in as_completed(futs):
                fut.result()
    finally:
        os.close(out_fd)

    if os.path.exists(meta_path):
        os.remove(meta_path)
    overall_state["completed_bytes"] += total_size
    overall_state["files_done"] += 1
    print(f"[DONE] {item['name']}", flush=True)


def main():
    default_out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models",
        "qwen4-35b-a3b",
    )
    out_dir = sys.argv[1] if len(sys.argv) > 1 else default_out
    os.makedirs(out_dir, exist_ok=True)
    status_path = os.path.join(os.path.dirname(out_dir), "download_status.json")
    overall = {"completed_bytes": 0, "files_done": 0}
    t_start = time.perf_counter()
    for item in FILES:
        download_file(item, out_dir, status_path, overall)
    elapsed = time.perf_counter() - t_start
    write_status(
        status_path,
        {
            "state": "complete",
            "current_file": "",
            "file_percent": 100.0,
            "speed_mbps": 0.0,
            "eta_seconds": 0,
            "overall_completed_files": len(FILES),
            "overall_total_files": len(FILES),
            "elapsed_seconds": round(elapsed, 1),
            "updated_at": time.time(),
        },
    )
    print(f"ALL DOWNLOADS COMPLETE in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
