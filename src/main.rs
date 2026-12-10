mod engine;
mod gateway;
mod profiles;
mod simd_bench;
mod win_tuner;

use engine::EngineManager;
use gateway::{build_router, AppState};
use profiles::execute_autotune;
use simd_bench::run_quick_silicon_bench;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::RwLock;
use win_tuner::{query_memory_stats, tune_current_process};

fn detect_root_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LLMTUNER_ROOT") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // Check exe dir, parent, or grandparent (e.g. target/release/LLMtuner.exe -> project root)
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
            let mut backend_port: u16 = 8081;
            let mut i = if cmd == "serve" { 1 } else { 0 };
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 1;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8080);
                        i += 1;
                    }
                    "--backend-port" if i + 1 < args.len() => {
                        backend_port = args[i + 1].parse().unwrap_or(8081);
                        i += 1;
                    }
                    _ => {}
                }
                i += 1;
            }
            run_server(&host, port, backend_port).await;
        }
    }
}

async fn run_server(host: &str, port: u16, backend_port: u16) {
    let root = detect_root_dir();
    println!("================================================================");
    println!("  LLMtuner Native Zen 3 Engine & Universal Harness Gateway");
    println!("  Root     : {}", root.display());
    println!("  Web HUD  : http://{host}:{port}");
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
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind {addr}: {e}"));
    println!("  [READY] Listening on http://{addr}");
    axum::serve(listener, app).await.unwrap();
}

fn run_cli_bench() {
    let hw = run_quick_silicon_bench();
    let mem = query_memory_stats();
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "silicon": hw,
        "memory": mem
    })).unwrap());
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
    println!("# PowerShell — Plug LLMtuner into Claude Code, Codex, OpenAI, CrewAI, LangChain, Ollama:");
    println!("$env:OPENAI_BASE_URL = \"http://127.0.0.1:8080/v1\"");
    println!("$env:OPENAI_API_KEY = \"LLMtuner-local\"");
    println!("$env:ANTHROPIC_BASE_URL = \"http://127.0.0.1:8080\"");
    println!("$env:ANTHROPIC_API_KEY = \"LLMtuner-local\"");
    println!("$env:OLLAMA_HOST = \"http://127.0.0.1:8080\"");
}

async fn run_cli_autotune(target: &str) {
    // If daemon is already running on 8080, trigger via HTTP and stream progress
    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", 8080)).await {
        let payload = serde_json::to_vec(&serde_json::json!({ "target": target })).unwrap();
        let req = format!(
            "POST /api/autotune HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let _ = stream.write_all(req.as_bytes()).await;
        let _ = stream.write_all(&payload).await;
        drop(stream);

        println!("[LLMtuner] Triggered Auto-Tune ('{target}') on running daemon (127.0.0.1:8080)...");
        let mut last_msg = String::new();
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            let Ok(mut st_stream) = TcpStream::connect(("127.0.0.1", 8080)).await else {
                break;
            };
            let _ = st_stream
                .write_all(b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n\r\n")
                .await;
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

    // Standalone CLI execution when daemon is not running
    let root = detect_root_dir();
    println!(
        "[LLMtuner] Running standalone hardware Auto-Tune ('{target}') in {}",
        root.display()
    );
    let engine = EngineManager::new(root, 8089);
    match execute_autotune(engine.clone(), target.to_string()).await {
        Ok(()) => {
            println!("[LLMtuner] Auto-Tune complete! Saved optimal profiles to profiles\\optimal_profiles.json.");
        }
        Err(e) => {
            eprintln!("[LLMtuner] Auto-Tune error: {e}");
            std::process::exit(1);
        }
    }
}

async fn run_cli_status() {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", 8080)).await else {
        eprintln!("LLMtuner daemon is not running on 127.0.0.1:8080. Start it with: LLMtuner.exe serve");
        std::process::exit(1);
    };
    let req = "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n\r\n";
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
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", 8080)).await else {
        eprintln!("LLMtuner daemon is not running on 127.0.0.1:8080. Start it with: LLMtuner.exe serve");
        std::process::exit(1);
    };
    let payload = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": p}],
        "stream": true
    }))
    .unwrap();
    let hdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
