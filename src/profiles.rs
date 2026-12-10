use crate::engine::{EngineConfig, EngineManager, ModelSpec, VulkanGpuInfo};
use crate::win_tuner::query_memory_stats;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const BENCH_PROMPT: &str = "You are benchmarking local C systems code generation. \
Write a self-contained C11 lock-free single-producer single-consumer (SPSC) ring buffer \
header implementation using <stdatomic.h> and <stdint.h> with capacity 256 (power-of-two mask), \
explicit memory_order_acquire and memory_order_release barriers, cache-line alignment (64 bytes) \
between head and tail indices to prevent false sharing, plus push, pop, size, and is_empty \
inline functions. Output clean C11 code only without markdown prose.";

const WARMUP_PROMPT: &str = "Write a 1-line C macro MIN(a,b). Code only.";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchSettingRun {
    pub setting: String,
    pub backend: String,
    pub mtp_mode: String,
    pub threads_decode: u32,
    pub threads_batch: u32,
    pub read_tps: f64,
    pub write_tps: f64,
    pub draft_accept_pct: f64,
    pub mean_accept_len: f64,
    pub free_ram_gib: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedModelProfile {
    pub model_id: String,
    pub model_name: String,
    pub best_setting: String,
    pub backend: String,
    pub mtp_mode: String,
    pub threads_decode: u32,
    pub threads_batch: u32,
    pub ctx_size: u32,
    pub best_read_tps: f64,
    pub best_write_tps: f64,
    pub runs: Vec<BenchSettingRun>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareProfileSet {
    pub hardware_id: String,
    pub cpu_arch: String,
    pub physical_cores: u32,
    pub logical_threads: u32,
    pub gpu_name: String,
    pub models: BTreeMap<String, SavedModelProfile>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProfilesDatabase {
    pub machines: BTreeMap<String, HardwareProfileSet>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneState {
    pub running: bool,
    pub target: String,
    pub current_model_id: String,
    pub current_model_name: String,
    pub current_setting: String,
    pub completed_steps: usize,
    pub total_steps: usize,
    pub last_message: String,
    pub recent_runs: Vec<BenchSettingRun>,
}

impl Default for AutotuneState {
    fn default() -> Self {
        Self {
            running: false,
            target: String::new(),
            current_model_id: String::new(),
            current_model_name: String::new(),
            current_setting: String::new(),
            completed_steps: 0,
            total_steps: 0,
            last_message: "Idle".to_string(),
            recent_runs: Vec::new(),
        }
    }
}

pub fn make_hardware_id(cpu_brand: &str, phys: u32, logi: u32, gpu_name: &str) -> String {
    format!(
        "{} | {}C/{}T | {}",
        cpu_brand.trim(),
        phys,
        logi,
        gpu_name.trim()
    )
}

pub fn profiles_file_path(root_dir: &Path) -> PathBuf {
    root_dir.join("profiles").join("optimal_profiles.json")
}

pub fn load_profiles_db(root_dir: &Path) -> ProfilesDatabase {
    let p = profiles_file_path(root_dir);
    if let Ok(txt) = std::fs::read_to_string(&p) {
        if let Ok(db) = serde_json::from_str::<ProfilesDatabase>(&txt) {
            return db;
        }
    }
    ProfilesDatabase::default()
}

pub fn save_profiles_db(root_dir: &Path, db: &ProfilesDatabase) -> Result<(), String> {
    let p = profiles_file_path(root_dir);
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = PathBuf::from(format!("{}.tmp", p.display()));
    let txt = serde_json::to_string_pretty(db).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, txt).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &p).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn resolve_optimal_config_for_model(
    db: &ProfilesDatabase,
    hardware_id: &str,
    model: &ModelSpec,
    gpu: &VulkanGpuInfo,
    phys: u32,
    logi: u32,
) -> (EngineConfig, Option<SavedModelProfile>) {
    if let Some(hw_set) = db.machines.get(hardware_id) {
        if let Some(saved) = hw_set.models.get(&model.id) {
            let backend = if saved.backend == "vulkan" && !gpu.available {
                "avx2".to_string()
            } else {
                saved.backend.clone()
            };
            return (
                EngineConfig {
                    model_id: model.id.clone(),
                    backend,
                    mtp_mode: saved.mtp_mode.clone(),
                    ctx_size: saved.ctx_size.max(4096),
                    threads_decode: saved.threads_decode.clamp(1, logi.max(1)),
                    threads_batch: saved.threads_batch.clamp(1, logi.max(1)),
                },
                Some(saved.clone()),
            );
        }
    }

    // Smart hardware-scaled heuristic when running on a new PC (e.g. HP AIO) prior to Auto-Tune
    let discrete_fits = gpu.available
        && gpu.is_discrete
        && model.size_gib <= ((gpu.free_mib as f64) / 1024.0 - 1.2).max(1.5);
    let tiny_q8_igpu = gpu.available && !gpu.is_discrete && model.id == "lfm3-1.7b";

    let backend = if discrete_fits || tiny_q8_igpu {
        "vulkan".to_string()
    } else {
        "avx2".to_string()
    };

    let mtp_mode = if model.supports_native_mtp {
        "mtp3".to_string()
    } else if model.size_gib <= 1.5 {
        "ngram".to_string()
    } else {
        "off".to_string()
    };

    (
        EngineConfig {
            model_id: model.id.clone(),
            backend,
            mtp_mode,
            ctx_size: 16384,
            threads_decode: phys.max(1),
            threads_batch: logi.max(1),
        },
        None,
    )
}

pub fn candidate_settings_for_model(
    model: &ModelSpec,
    gpu: &VulkanGpuInfo,
    phys: u32,
    logi: u32,
) -> Vec<(String, EngineConfig)> {
    let mut cands = Vec::new();

    cands.push((
        format!("AVX2 {phys}C/{logi}T (Spec OFF)"),
        EngineConfig {
            model_id: model.id.clone(),
            backend: "avx2".into(),
            mtp_mode: "off".into(),
            ctx_size: 8192,
            threads_decode: phys,
            threads_batch: logi,
        },
    ));

    let (spec_label, spec_mode) = if model.supports_native_mtp {
        (format!("AVX2 {phys}C/{logi}T + Native MTP"), "mtp3")
    } else {
        (format!("AVX2 {phys}C/{logi}T + NGram Spec"), "ngram")
    };
    cands.push((
        spec_label,
        EngineConfig {
            model_id: model.id.clone(),
            backend: "avx2".into(),
            mtp_mode: spec_mode.into(),
            ctx_size: 8192,
            threads_decode: phys,
            threads_batch: logi,
        },
    ));

    if logi > phys {
        cands.push((
            format!("AVX2 {logi}T/{logi}T (All SMT)"),
            EngineConfig {
                model_id: model.id.clone(),
                backend: "avx2".into(),
                mtp_mode: "off".into(),
                ctx_size: 8192,
                threads_decode: logi,
                threads_batch: logi,
            },
        ));
    }

    if gpu.available {
        cands.push((
            format!("Vulkan GPU ({})", gpu.name),
            EngineConfig {
                model_id: model.id.clone(),
                backend: "vulkan".into(),
                mtp_mode: "off".into(),
                ctx_size: 8192,
                threads_decode: phys,
                threads_batch: logi,
            },
        ));
        if gpu.is_discrete && model.supports_native_mtp {
            cands.push((
                format!("Vulkan GPU ({}) + Native MTP", gpu.name),
                EngineConfig {
                    model_id: model.id.clone(),
                    backend: "vulkan".into(),
                    mtp_mode: "mtp3".into(),
                    ctx_size: 8192,
                    threads_decode: phys,
                    threads_batch: logi,
                },
            ));
        }
    }

    cands
}

async fn post_backend_completion(port: u16, prompt: &str, max_tokens: u32) -> Result<Value, String> {
    let body = json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false,
        "timings_per_token": true,
        "reasoning_effort": "off",
        "chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": "off"
        }
    });
    let payload = serde_json::to_vec(&body).map_err(|e| e.to_string())?;

    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| format!("Connect error: {e}"))?;
    let _ = stream.set_nodelay(true);

    let hdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(hdr.as_bytes()).await.map_err(|e| e.to_string())?;
    stream.write_all(&payload).await.map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).await.map_err(|e| e.to_string())?;
    let mut chunked = false;
    let mut clen: Option<usize> = None;
    loop {
        let mut hl = String::new();
        let n = reader.read_line(&mut hl).await.map_err(|e| e.to_string())?;
        if n == 0 || hl == "\r\n" || hl == "\n" {
            break;
        }
        let low = hl.to_ascii_lowercase();
        if low.starts_with("transfer-encoding:") && low.contains("chunked") {
            chunked = true;
        } else if low.starts_with("content-length:") {
            if let Some(v) = low.split(':').nth(1) {
                clen = v.trim().parse::<usize>().ok();
            }
        }
    }

    let raw = if chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).await.unwrap_or(0) == 0 {
                break;
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let csz = usize::from_str_radix(hex, 16).unwrap_or(0);
            if csz == 0 {
                break;
            }
            let st = out.len();
            out.resize(st + csz, 0);
            reader.read_exact(&mut out[st..]).await.map_err(|e| e.to_string())?;
            let mut crlf = [0_u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
        }
        out
    } else if let Some(len) = clen {
        let mut out = vec![0_u8; len];
        reader.read_exact(&mut out).await.map_err(|e| e.to_string())?;
        out
    } else {
        let mut out = Vec::new();
        reader.read_to_end(&mut out).await.map_err(|e| e.to_string())?;
        out
    };

    serde_json::from_slice(&raw).map_err(|e| format!("JSON parse error: {e}"))
}

pub async fn execute_autotune(engine: Arc<EngineManager>, target: String) -> Result<(), String> {
    {
        let mut st = engine.autotune.write().await;
        if st.running {
            return Err("Auto-tune benchmark is already running.".to_string());
        }
        st.running = true;
        st.target = target.clone();
        st.completed_steps = 0;
        st.total_steps = 0;
        st.recent_runs.clear();
        st.last_message = "Preparing auto-tune suite...".to_string();
    }

    let models = engine.discover_models();
    let targets: Vec<ModelSpec> = if target == "all" {
        models.into_iter().filter(|m| m.ready).collect()
    } else {
        models
            .into_iter()
            .filter(|m| m.ready && m.id == target)
            .collect()
    };

    if targets.is_empty() {
        let mut st = engine.autotune.write().await;
        st.running = false;
        st.last_message = format!("No ready model matching '{target}' found.");
        return Err(format!("No ready model matching '{target}' found."));
    }

    let phys = engine.physical_cores;
    let logi = engine.logical_threads;
    let total_steps: usize = targets
        .iter()
        .map(|m| candidate_settings_for_model(m, &engine.gpu_info, phys, logi).len())
        .sum();

    {
        let mut st = engine.autotune.write().await;
        st.total_steps = total_steps;
    }

    let prev_model_id = engine.config.read().await.model_id.clone();
    let mut step_counter = 0_usize;

    for m in &targets {
        let cands = candidate_settings_for_model(m, &engine.gpu_info, phys, logi);
        let gen_tokens = if m.size_gib >= 10.0 { 80 } else { 112 };
        let mut model_runs: Vec<BenchSettingRun> = Vec::new();

        for (s_label, cfg_cand) in cands {
            {
                let mut st = engine.autotune.write().await;
                st.current_model_id = m.id.clone();
                st.current_model_name = m.name.clone();
                st.current_setting = s_label.clone();
                st.last_message = format!("Benchmarking {} — {}...", m.name, s_label);
            }

            if engine
                .apply_config_and_restart(cfg_cand.clone(), true)
                .await
                .is_ok()
                && engine.wait_until_ready(90).await.is_ok()
            {
                let actual_backend = engine.config.read().await.backend.clone();
                if !(cfg_cand.backend == "vulkan" && actual_backend != "vulkan") {
                    let _ = post_backend_completion(engine.backend_port, WARMUP_PROMPT, 12).await;
                    let nonce = format!(
                        "{BENCH_PROMPT}\n/* tune_nonce_{}_{} */",
                        m.id,
                        step_counter
                    );
                    if let Ok(val) =
                        post_backend_completion(engine.backend_port, &nonce, gen_tokens).await
                    {
                        engine.update_timings_from_json(&val).await;
                        if let Some(tm) = val.get("timings") {
                            let rtps = ((tm
                                .get("prompt_per_second")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0))
                                * 10.0)
                                .round()
                                / 10.0;
                            let wtps = ((tm
                                .get("predicted_per_second")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0))
                                * 10.0)
                                .round()
                                / 10.0;
                            let dn = tm.get("draft_n").and_then(|v| v.as_u64()).unwrap_or(0);
                            let da = tm
                                .get("draft_n_accepted")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            let pn = tm
                                .get("predicted_n")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(gen_tokens as u64);
                            let acc_pct = if dn > 0 {
                                (((da as f64) / (dn as f64)) * 1000.0).round() / 10.0
                            } else {
                                0.0
                            };
                            let mean_len = if dn > 0 {
                                let steps = (pn.saturating_sub(da)).max(1) as f64;
                                (((pn as f64) / steps) * 100.0).round() / 100.0
                            } else {
                                1.0
                            };
                            let free_ram = query_memory_stats().os_free_gib;
                            let run_rec = BenchSettingRun {
                                setting: s_label.clone(),
                                backend: cfg_cand.backend.clone(),
                                mtp_mode: cfg_cand.mtp_mode.clone(),
                                threads_decode: cfg_cand.threads_decode,
                                threads_batch: cfg_cand.threads_batch,
                                read_tps: rtps,
                                write_tps: wtps,
                                draft_accept_pct: acc_pct,
                                mean_accept_len: mean_len,
                                free_ram_gib: free_ram,
                            };
                            model_runs.push(run_rec.clone());
                            let mut st = engine.autotune.write().await;
                            st.recent_runs.push(run_rec);
                        }
                    }
                }
            }

            step_counter += 1;
            {
                let mut st = engine.autotune.write().await;
                st.completed_steps = step_counter;
            }
        }

        if let Some(best) = model_runs.iter().max_by(|a, b| {
            a.write_tps
                .partial_cmp(&b.write_tps)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.read_tps
                        .partial_cmp(&b.read_tps)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        }) {
            let best_read = model_runs
                .iter()
                .map(|r| r.read_tps)
                .fold(0.0_f64, f64::max);
            let saved = SavedModelProfile {
                model_id: m.id.clone(),
                model_name: m.name.clone(),
                best_setting: best.setting.clone(),
                backend: best.backend.clone(),
                mtp_mode: best.mtp_mode.clone(),
                threads_decode: best.threads_decode,
                threads_batch: best.threads_batch,
                ctx_size: 16384,
                best_read_tps: best_read,
                best_write_tps: best.write_tps,
                runs: model_runs,
            };
            engine.save_model_profile(saved).await;
        }
    }

    // Activate winning optimal profile for the selected (or previous) model
    let final_id = if target == "all" {
        prev_model_id
    } else {
        target.clone()
    };
    let _ = engine.select_model_with_optimal_profile(&final_id).await;

    {
        let mut st = engine.autotune.write().await;
        st.running = false;
        st.current_setting.clear();
        st.last_message = "Auto-tune complete. Optimal speed profiles saved.".to_string();
    }
    Ok(())
}
