mod engine;
mod gateway;
mod profiles;
mod simd_bench;
mod win_tuner;

use engine::EngineManager;
use gateway::{build_router, AppState};
use profiles::execute_autotune;
use simd_bench::run_quick_silicon_bench;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::RwLock;
use win_tuner::{make_socket_non_inheritable, query_memory_stats, tune_current_process};

fn detect_root_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LLMTUNER_ROOT") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..4 {
            if let Some(ref d) = cur {
                if d.join("engine").exists() {
                    return d.clone();
                }
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn read_active_port(root: &Path) -> u16 {
    let p = root.join("active_endpoint.json");
    if let Ok(txt) = std::fs::read_to_string(p) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(port) = v.get("port").and_then(|x| x.as_u64()) {
                return port as u16;
            }
        }
    }
    8080
}

fn write_active_endpoint(root: &Path, host: &str, port: u16, backend_port: u16) {
    let p = root.join("active_endpoint.json");
    let payload = serde_json::json!({
        "host": host,
        "port": port,
        "backend_port": backend_port,
        "url": format!("http://{host}:{port}"),
        "hud_url": format!("http://{host}:{port}/hud"),
        "openai_base_url": format!("http://{host}:{port}/v1"),
        "anthropic_base_url": format!("http://{host}:{port}"),
        "ollama_host": format!("http://{host}:{port}"),
    });
    if let Ok(s) = serde_json::to_string_pretty(&payload) {
        let _ = std::fs::write(p, s);
    }

    // Keep OpenCode's llmtuner provider baseURL synced to the live bound port
    if let Ok(home) = std::env::var("USERPROFILE") {
        let oc_path = std::path::PathBuf::from(home)
            .join(".config")
            .join("opencode")
            .join("opencode.json");
        if let Ok(raw) = std::fs::read_to_string(&oc_path) {
            if let Ok(mut doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(opts) = doc
                    .pointer_mut("/provider/llmtuner/options")
                    .and_then(|v| v.as_object_mut())
                {
                    let target_url = format!("http://{host}:{port}/v1");
                    let cur_url = opts
                        .get("baseURL")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if cur_url != target_url {
                        opts.insert("baseURL".to_string(), serde_json::Value::String(target_url));
                        if let Ok(updated) = serde_json::to_string_pretty(&doc) {
                            let _ = std::fs::write(&oc_path, updated);
                        }
                    }
                }
            }
        }
    }
}

async fn bind_gateway_listener(host: &str, preferred_port: u16, strict_port: bool) -> (TcpListener, u16) {
    let mut candidates = vec![preferred_port];
    if !strict_port {
        for &p in &[8088_u16, 8090, 8095, 8880, 18080, 18088] {
            if p != preferred_port {
                candidates.push(p);
            }
        }
    }

    let mut last_err = String::new();
    for port in candidates {
        let addr = format!("{host}:{port}");
        match TcpListener::bind(&addr).await {
            Ok(listener) => {
                #[cfg(windows)]
                {
                    use std::os::windows::io::AsRawSocket;
                    make_socket_non_inheritable(listener.as_raw_socket());
                }
                if port != preferred_port {
                    println!(
                        "  [PORT] {host}:{preferred_port} is occupied by another service; automatically bound {host}:{port}"
                    );
                }
                return (listener, port);
            }
            Err(e) => {
                last_err = format!("{addr} -> {e}");
            }
        }
    }

    eprintln!("  [ERROR] Could not bind any local gateway port ({last_err}).");
    eprintln!("  Pass an explicit free port with: LLMtuner.exe serve --port 9090");
    std::process::exit(1);
}

async fn pick_free_backend_port(preferred: u16, avoid_gateway: u16) -> u16 {
    let mut candidates = vec![preferred];
    for p in 8081_u16..=8130_u16 {
        if p != preferred {
            candidates.push(p);
        }
    }
    for p in candidates {
        if p == avoid_gateway {
            continue;
        }
        if let Ok(test_listener) = TcpListener::bind(("127.0.0.1", p)).await {
            drop(test_listener);
            return p;
        }
    }
    preferred
}

fn open_browser_url(url: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(0x08000000)
            .spawn();
    }
}

#[tokio::main]
async fn main() {
    tune_current_process();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("serve");

    match cmd {
        "bench" => run_cli_bench(),
        "models" => run_cli_models(),
        "env" => run_cli_env(),
        "status" => run_cli_status().await,
        "autotune" => {
            let target = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| "all".to_string());
            run_cli_autotune(&target).await;
        }
        "run" => {
            let prompt = args.iter().skip(1).cloned().collect::<Vec<_>>().join(" ");
            run_cli_prompt(&prompt).await;
        }
        "serve" | _ => {
            let mut host = "127.0.0.1".to_string();
            let mut port: u16 = 8080;
            let mut strict_port = false;
            let mut backend_port: u16 = 8081;
            let mut open_browser = false;
            let mut i = if cmd == "serve" { 1 } else { 0 };
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 1;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8080);
                        strict_port = true;
                        i += 1;
                    }
                    "--backend-port" if i + 1 < args.len() => {
                        backend_port = args[i + 1].parse().unwrap_or(8081);
                        i += 1;
                    }
                    "--open" => {
                        open_browser = true;
                    }
                    _ => {}
                }
                i += 1;
            }
            run_server(&host, port, strict_port, backend_port, open_browser).await;
        }
    }
}

async fn run_server(
    host: &str,
    preferred_port: u16,
    strict_port: bool,
    preferred_backend_port: u16,
    open_browser: bool,
) {
    let root = detect_root_dir();

    // Bind gateway socket FIRST (non-inheritable!) before spawning backend child processes
    let (listener, port) = bind_gateway_listener(host, preferred_port, strict_port).await;
    let backend_port = pick_free_backend_port(preferred_backend_port, port).await;
    write_active_endpoint(&root, host, port, backend_port);

    println!("================================================================");
    println!("  LLMtuner Native Zen 3 Engine & Universal Harness Gateway");
    println!("  Root     : {}", root.display());
    println!("  Web HUD  : http://{host}:{port}/hud");
    println!("  OpenAI   : http://{host}:{port}/v1");
    println!("  Anthropic: http://{host}:{port}/v1/messages");
    println!("  Ollama   : http://{host}:{port}/api");
    println!("================================================================");

    let hw = tokio::task::spawn_blocking(run_quick_silicon_bench)
        .await
        .unwrap_or_else(|_| run_quick_silicon_bench());
    let mem = query_memory_stats();
    println!(
        "  Silicon  : {} ({}C/{}T)",
        hw.cpu_arch, hw.physical_cores, hw.logical_threads
    );
    println!(
        "  SIMD/RAM : {} GFLOPS FP32 | {} GOP/s INT8 | {} GB/s DDR4 | {} GiB Free",
        hw.fp32_fma_gflops, hw.int8_dot_gops, hw.ddr4_read_gbps, mem.os_free_gib
    );

    let engine = EngineManager::new(root, backend_port);
    if let Err(e) = engine.start_initial().await {
        eprintln!("  [WARN] Initial backend launch: {e}");
    }

    let state = Arc::new(AppState {
        engine,
        hw_bench: RwLock::new(hw),
    });

    let app = build_router(state);
    println!("  [READY] Listening on http://{host}:{port}/hud");
    if open_browser {
        open_browser_url(&format!("http://{host}:{port}/hud"));
    }
    axum::serve(listener, app).await.unwrap();
}

fn run_cli_bench() {
    let hw = run_quick_silicon_bench();
    let mem = query_memory_stats();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "silicon": hw,
            "memory": mem
        }))
        .unwrap()
    );
}

fn run_cli_models() {
    let root = detect_root_dir();
    let models = EngineManager::discover_models_in(&root);
    for m in models {
        println!(
            "[{}] {:<20} | {:>6.2} GiB | {:<12} | {}",
            if m.ready { "READY" } else { "DL..." },
            m.id,
            m.size_gib,
            m.active_params,
            m.path.display()
        );
    }
}

fn run_cli_env() {
    let root = detect_root_dir();
    let port = read_active_port(&root);
    println!("# PowerShell — Plug LLMtuner into Claude Code, Codex, OpenAI, CrewAI, LangChain, Ollama:");
    println!("$env:OPENAI_BASE_URL = \"http://127.0.0.1:{port}/v1\"");
    println!("$env:OPENAI_API_KEY = \"LLMtuner-local\"");
    println!("$env:ANTHROPIC_BASE_URL = \"http://127.0.0.1:{port}\"");
    println!("$env:ANTHROPIC_API_KEY = \"LLMtuner-local\"");
    println!("$env:OLLAMA_HOST = \"http://127.0.0.1:{port}\"");
}

async fn run_cli_autotune(target: &str) {
    let root = detect_root_dir();
    let port = read_active_port(&root);
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)).await {
        let payload = serde_json::to_vec(&serde_json::json!({ "target": target })).unwrap();
        let req = format!(
            "POST /api/autotune HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let _ = stream.write_all(req.as_bytes()).await;
        let _ = stream.write_all(&payload).await;
        drop(stream);

        println!(
            "[LLMtuner] Triggered Auto-Tune ('{target}') on running daemon (127.0.0.1:{port})..."
        );
        let mut last_msg = String::new();
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            let Ok(mut st_stream) = TcpStream::connect(("127.0.0.1", port)).await else {
                break;
            };
            let get_req = format!(
                "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            let _ = st_stream.write_all(get_req.as_bytes()).await;
            let mut reader = BufReader::new(st_stream);
            let mut skip = true;
            let mut body = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                    break;
                }
                if skip {
                    if line == "\r\n" || line == "\n" {
                        skip = false;
                    }
                } else {
                    body.push_str(&line);
                }
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) {
                let running = v
                    .pointer("/autotune/running")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                let msg = v
                    .pointer("/autotune/last_message")
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                let done = v
                    .pointer("/autotune/completed_steps")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                let tot = v
                    .pointer("/autotune/total_steps")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                let full = format!("[{done}/{tot}] {msg}");
                if full != last_msg {
                    println!("{full}");
                    last_msg = full;
                }
                if !running && done > 0 {
                    break;
                }
            }
        }
        return;
    }

    println!(
        "[LLMtuner] Running standalone hardware Auto-Tune ('{target}') in {}",
        root.display()
    );
    let bport = pick_free_backend_port(8089, 0).await;
    let engine = EngineManager::new(root, bport);
    match execute_autotune(engine.clone(), target.to_string()).await {
        Ok(()) => {
            println!(
                "[LLMtuner] Auto-Tune complete! Saved optimal profiles to profiles\\optimal_profiles.json."
            );
        }
        Err(e) => {
            eprintln!("[LLMtuner] Auto-Tune error: {e}");
            std::process::exit(1);
        }
    }
}

async fn run_cli_status() {
    let root = detect_root_dir();
    let port = read_active_port(&root);
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)).await else {
        eprintln!(
            "LLMtuner daemon is not running on 127.0.0.1:{port}. Start it with: .\\start-llmtuner.bat"
        );
        std::process::exit(1);
    };
    let req = format!(
        "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    let _ = stream.write_all(req.as_bytes()).await;
    let mut reader = BufReader::new(stream);
    let mut skip_headers = true;
    let mut body = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
            break;
        }
        if skip_headers {
            if line == "\r\n" || line == "\n" {
                skip_headers = false;
            }
        } else {
            body.push_str(&line);
        }
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) {
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
    } else {
        println!("{body}");
    }
}

async fn run_cli_prompt(prompt: &str) {
    let p = if prompt.trim().is_empty() {
        "Write a concise lock-free C11 ring buffer push function."
    } else {
        prompt
    };
    let root = detect_root_dir();
    let port = read_active_port(&root);
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)).await else {
        eprintln!(
            "LLMtuner daemon is not running on 127.0.0.1:{port}. Start it with: .\\start-llmtuner.bat"
        );
        std::process::exit(1);
    };
    let payload = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": p}],
        "stream": true
    }))
    .unwrap();
    let hdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(hdr.as_bytes()).await;
    let _ = stream.write_all(&payload).await;

    let mut reader = BufReader::new(stream);
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
            break;
        }
        let tr = line.trim();
        if tr.starts_with("data:") {
            let d = tr.trim_start_matches("data:").trim();
            if d == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(d) {
                if let Some(txt) = v
                    .pointer("/choices/0/delta/content")
                    .and_then(|x| x.as_str())
                {
                    print!("{txt}");
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                }
            }
        }
    }
    println!();
}
