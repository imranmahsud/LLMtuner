use crate::profiles::{
    load_profiles_db, make_hardware_id, resolve_optimal_config_for_model, save_profiles_db,
    AutotuneState, HardwareProfileSet, ProfilesDatabase, SavedModelProfile,
};
use crate::simd_bench::read_cpu_brand_string;
use crate::win_tuner::ProcessJobGuard;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Notify, RwLock};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VulkanGpuInfo {
    pub available: bool,
    pub name: String,
    pub free_mib: u64,
    pub is_discrete: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub arch_badge: String,
    pub path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub dflash_path: Option<PathBuf>,
    pub mtp_draft_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub supports_native_mtp: bool,
    pub supports_dflash2: bool,
    pub supports_ple_lazy: bool,
    pub requires_fa_off_for_mtp: bool,
    pub size_gib: f64,
    pub active_params: String,
    pub ready: bool,
    pub download_cmd: String,
    pub download_urls: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineConfig {
    pub model_id: String,
    pub backend: String,   // "avx2" | "vulkan"
    pub mtp_mode: String,  // "off" | "mtp1" | "mtp2" | "mtp3" | "dflash2" | "ngram"
    pub ctx_size: u32,     // default 16384
    pub threads_decode: u32,
    pub threads_batch: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub state: String,
    pub active_model_id: String,
    pub active_model_name: String,
    pub active_subtitle: String,
    pub active_chip_badge: String,
    pub gpu_name: String,
    pub optimal_profile_active: bool,
    pub optimal_profile_summary: String,
    pub read_tok_per_sec: f64,
    pub read_tokens: u64,
    pub read_seconds: f64,
    pub write_tok_per_sec: f64,
    pub write_tokens: u64,
    pub write_seconds: f64,
    pub draft_total: u64,
    pub draft_accepted: u64,
    pub mtp_accept_pct: f64,
    pub mean_accept_len: f64,
    pub total_requests: u64,
    pub backend_port: u16,
    pub backend_pid: Option<u32>,
    pub active_cli_args: Vec<String>,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct DownloadStatus {
    pub state: String,
    pub current_file: String,
    pub file_bytes: u64,
    pub file_total: u64,
    pub file_percent: f64,
    pub speed_mbps: f64,
    pub eta_seconds: u64,
    pub overall_completed_files: usize,
    pub overall_total_files: usize,
}

pub struct EngineManager {
    pub root_dir: PathBuf,
    pub backend_port: u16,
    pub cpu_brand: String,
    pub cpu_short: String,
    pub hardware_id: String,
    pub physical_cores: u32,
    pub logical_threads: u32,
    pub gpu_info: VulkanGpuInfo,
    pub config: RwLock<EngineConfig>,
    pub telemetry: RwLock<TelemetrySnapshot>,
    pub profiles_db: RwLock<ProfilesDatabase>,
    pub autotune: RwLock<AutotuneState>,
    pub logs: RwLock<VecDeque<String>>,
    child: Mutex<Option<Child>>,
    restart_lock: Mutex<()>,
    job_guard: Option<ProcessJobGuard>,
    user_pinned_model: RwLock<bool>,
    needs_avx2_fallback: AtomicBool,
    fallback_notify: Notify,
}

fn probe_vulkan_gpu(root_dir: &Path) -> VulkanGpuInfo {
    let bench_exe = root_dir
        .join("engine")
        .join("vulkan")
        .join("llama-bench.exe");
    if !bench_exe.exists() {
        return VulkanGpuInfo {
            available: false,
            name: "No Vulkan Binary".to_string(),
            free_mib: 0,
            is_discrete: false,
        };
    }
    let out = std::process::Command::new(&bench_exe)
        .arg("--list-devices")
        .output();
    if let Ok(o) = out {
        let txt = format!(
            "{}\n{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        for line in txt.lines() {
            let tr = line.trim();
            if tr.starts_with("Vulkan0:") {
                let after = tr.trim_start_matches("Vulkan0:").trim();
                let name = after
                    .split('(')
                    .next()
                    .unwrap_or("Vulkan GPU")
                    .trim()
                    .to_string();
                let free_mib = after
                    .split(',')
                    .nth(1)
                    .and_then(|s| s.trim().split_whitespace().next())
                    .and_then(|n| n.parse::<u64>().ok())
                    .unwrap_or(4096);
                let low = name.to_ascii_lowercase();
                let is_discrete = low.contains("nvidia")
                    || low.contains("rtx")
                    || low.contains("gtx")
                    || low.contains("rx ")
                    || low.contains("arc ");
                return VulkanGpuInfo {
                    available: true,
                    name,
                    free_mib,
                    is_discrete,
                };
            }
        }
    }
    VulkanGpuInfo {
        available: false,
        name: "CPU Only".to_string(),
        free_mib: 0,
        is_discrete: false,
    }
}

fn short_cpu_label(brand: &str) -> String {
    let cleaned = brand
        .replace("with Radeon Graphics", "")
        .replace("(R)", "")
        .replace("(TM)", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        "x86-64 AVX2".to_string()
    } else {
        cleaned
    }
}

impl EngineManager {
    pub fn new(root_dir: PathBuf, backend_port: u16) -> Arc<Self> {
        let cpu_brand = read_cpu_brand_string();
        let cpu_short = short_cpu_label(&cpu_brand);
        let gpu_info = probe_vulkan_gpu(&root_dir);
        let logical = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(8);
        let physical = if logical >= 4 {
            (logical / 2).max(2)
        } else {
            logical.max(1)
        };
        let hardware_id = make_hardware_id(&cpu_brand, physical, logical, &gpu_info.name);
        let profiles_db = load_profiles_db(&root_dir);

        let models = Self::discover_models_in(&root_dir);
        let initial_model = models
            .iter()
            .find(|m| m.id == "qwen4-35b-a3b" && m.ready)
            .or_else(|| models.iter().find(|m| m.id == "gemma-4-e4b" && m.ready))
            .or_else(|| models.iter().find(|m| m.id == "lfm2.5-8b-a1b" && m.ready))
            .or_else(|| models.iter().find(|m| m.ready))
            .cloned();

        let (cfg, init_name, init_sub, opt_active, opt_summary) = if let Some(m) = initial_model {
            let (opt_cfg, saved) = resolve_optimal_config_for_model(
                &profiles_db,
                &hardware_id,
                &m,
                &gpu_info,
                physical,
                logical,
            );
            let (is_opt, summary) = match saved {
                Some(sp) => (
                    true,
                    format!(
                        "★ Optimal: {} ({:.1} R / {:.1} W tok/s)",
                        sp.best_setting, sp.best_read_tps, sp.best_write_tps
                    ),
                ),
                None => (
                    false,
                    "Smart Default • Click Auto-Tune to benchmark on this PC".to_string(),
                ),
            };
            (opt_cfg, m.name, m.subtitle, is_opt, summary)
        } else {
            (
                EngineConfig {
                    model_id: "none".to_string(),
                    backend: "avx2".to_string(),
                    mtp_mode: "off".to_string(),
                    ctx_size: 16384,
                    threads_decode: physical,
                    threads_batch: logical,
                },
                "No Local Model Yet".to_string(),
                format!("{cpu_short} • Click 'Models' to download"),
                false,
                "Download a GGUF model to start".to_string(),
            )
        };

        let telem = TelemetrySnapshot {
            state: "STARTING".to_string(),
            active_model_id: cfg.model_id.clone(),
            active_model_name: init_name,
            active_subtitle: init_sub,
            active_chip_badge: format!("AVX2 {physical}C/{logical}T"),
            gpu_name: gpu_info.name.clone(),
            optimal_profile_active: opt_active,
            optimal_profile_summary: opt_summary,
            read_tok_per_sec: 0.0,
            read_tokens: 0,
            read_seconds: 0.0,
            write_tok_per_sec: 0.0,
            write_tokens: 0,
            write_seconds: 0.0,
            draft_total: 0,
            draft_accepted: 0,
            mtp_accept_pct: 0.0,
            mean_accept_len: 1.0,
            total_requests: 0,
            backend_port,
            backend_pid: None,
            active_cli_args: Vec::new(),
            last_error: None,
        };

        Arc::new(Self {
            root_dir,
            backend_port,
            cpu_brand,
            cpu_short,
            hardware_id,
            physical_cores: physical,
            logical_threads: logical,
            gpu_info,
            config: RwLock::new(cfg),
            telemetry: RwLock::new(telem),
            profiles_db: RwLock::new(profiles_db),
            autotune: RwLock::new(AutotuneState::default()),
            logs: RwLock::new(VecDeque::with_capacity(200)),
            child: Mutex::new(None),
            restart_lock: Mutex::new(()),
            job_guard: ProcessJobGuard::new(),
            user_pinned_model: RwLock::new(false),
            needs_avx2_fallback: AtomicBool::new(false),
            fallback_notify: Notify::new(),
        })
    }

    pub async fn save_model_profile(&self, profile: SavedModelProfile) {
        let mut db = self.profiles_db.write().await;
        let entry = db
            .machines
            .entry(self.hardware_id.clone())
            .or_insert_with(|| HardwareProfileSet {
                hardware_id: self.hardware_id.clone(),
                cpu_arch: self.cpu_brand.clone(),
                physical_cores: self.physical_cores,
                logical_threads: self.logical_threads,
                gpu_name: self.gpu_info.name.clone(),
                models: BTreeMap::new(),
            });
        entry.models.insert(profile.model_id.clone(), profile);
        let _ = save_profiles_db(&self.root_dir, &db);
    }

    pub async fn select_model_with_optimal_profile(
        self: &Arc<Self>,
        model_id: &str,
    ) -> Result<EngineConfig, String> {
        let models = self.discover_models();
        let model = models
            .iter()
            .find(|m| m.id == model_id && m.ready)
            .ok_or_else(|| format!("Model '{model_id}' is not downloaded or ready."))?
            .clone();

        let opt_cfg = {
            let db = self.profiles_db.read().await;
            let (cfg, _) = resolve_optimal_config_for_model(
                &db,
                &self.hardware_id,
                &model,
                &self.gpu_info,
                self.physical_cores,
                self.logical_threads,
            );
            cfg
        };
        self.apply_config_and_restart(opt_cfg.clone(), true).await?;
        Ok(opt_cfg)
    }

    pub fn discover_models(&self) -> Vec<ModelSpec> {
        Self::discover_models_in(&self.root_dir)
    }

    pub fn discover_models_in(root_dir: &Path) -> Vec<ModelSpec> {
        let mut list = Vec::new();
        let mut seen_paths = HashSet::new();

        let models_dir = root_dir.join("models");
        let home = std::env::var("USERPROFILE").unwrap_or_else(|_| r"C:\Users\Public".to_string());
        let lms_root = PathBuf::from(&home).join(".lmstudio").join("models");

        let resolve_first = |candidates: &[PathBuf], min_bytes: u64| -> (PathBuf, bool) {
            for p in candidates {
                if is_complete_gguf(p, min_bytes) {
                    return (p.clone(), true);
                }
            }
            (candidates[0].clone(), false)
        };

        // 1. Qwen4-35B-A3B Flagship MoE
        let q4_dir = models_dir.join("qwen4-35b-a3b");
        let q4_s1 = q4_dir.join("Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
        let q4_s2 = q4_dir.join("Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf");
        let q4_df = q4_dir.join("dflash-Qwen4-35B-A3B-Q4_K_M.gguf");
        let q4_ready =
            is_complete_gguf(&q4_s1, 1_000_000_000) && is_complete_gguf(&q4_s2, 1_000_000_000);
        let dflash_opt = if is_complete_gguf(&q4_df, 50_000_000) {
            Some(q4_df)
        } else {
            None
        };
        seen_paths.insert(q4_s1.clone());
        list.push(ModelSpec {
            id: "qwen4-35b-a3b".into(),
            name: "Qwen4-35B-A3B".into(),
            subtitle: "35B MoE (3B Active) • 20.5B NVMe PLE + Native MTP".into(),
            arch_badge: "35B MoE • Flagship Code & Reasoning".into(),
            path: q4_s1,
            ple_path: Some(q4_s2),
            dflash_path: dflash_opt.clone(),
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: true,
            supports_dflash2: dflash_opt.is_some(),
            supports_ple_lazy: true,
            requires_fa_off_for_mtp: false,
            size_gib: 16.42,
            active_params: "3.0B / 35B".into(),
            ready: q4_ready,
            download_cmd: "download-models.bat qwen4-35b-a3b".into(),
            download_urls: vec![
                "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf".into(),
                "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-AD-IQ2-Quality-v3-00002-of-00002.gguf".into(),
                "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf".into(),
            ],
        });

        // 2. Google Gemma-4-E4B-IT + Native MTP Drafter
        let g4_4b_dir = models_dir.join("gemma-4-e4b");
        let g4_4b_main = g4_4b_dir.join("gemma-4-E4B-it-Q4_K_M.gguf");
        let g4_4b_mtp = g4_4b_dir.join("mtp-gemma-4-E4B-it-Q8_0.gguf");
        let g4_4b_ready = is_complete_gguf(&g4_4b_main, 1_000_000_000);
        let g4_4b_mtp_opt = if is_complete_gguf(&g4_4b_mtp, 20_000_000) {
            Some(g4_4b_mtp)
        } else {
            None
        };
        seen_paths.insert(g4_4b_main.clone());
        list.push(ModelSpec {
            id: "gemma-4-e4b".into(),
            name: "Gemma-4-E4B-IT".into(),
            subtitle: "4B Effective • Google Gemma 4 + Native MTP Drafter".into(),
            arch_badge: "Gemma 4 E4B • High-Accuracy + MTP".into(),
            path: g4_4b_main,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: g4_4b_mtp_opt.clone(),
            mmproj_path: None,
            supports_native_mtp: g4_4b_mtp_opt.is_some(),
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 4.73,
            active_params: "4.0B".into(),
            ready: g4_4b_ready,
            download_cmd: "download-models.bat gemma-4-e4b".into(),
            download_urls: vec![
                "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf".into(),
                "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf".into(),
            ],
        });

        // 3. Google Gemma-4-E2B-IT + Native MTP Drafter
        let g4_2b_dir = models_dir.join("gemma-4-e2b");
        let g4_2b_main = g4_2b_dir.join("gemma-4-E2B-it-Q4_K_M.gguf");
        let g4_2b_mtp = g4_2b_dir.join("mtp-gemma-4-E2B-it-Q8_0.gguf");
        let g4_2b_ready = is_complete_gguf(&g4_2b_main, 500_000_000);
        let g4_2b_mtp_opt = if is_complete_gguf(&g4_2b_mtp, 20_000_000) {
            Some(g4_2b_mtp)
        } else {
            None
        };
        seen_paths.insert(g4_2b_main.clone());
        list.push(ModelSpec {
            id: "gemma-4-e2b".into(),
            name: "Gemma-4-E2B-IT".into(),
            subtitle: "2B Effective • Google Gemma 4 + Native MTP Drafter".into(),
            arch_badge: "Gemma 4 E2B • Fast + MTP".into(),
            path: g4_2b_main,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: g4_2b_mtp_opt.clone(),
            mmproj_path: None,
            supports_native_mtp: g4_2b_mtp_opt.is_some(),
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 2.98,
            active_params: "2.0B".into(),
            ready: g4_2b_ready,
            download_cmd: "download-models.bat gemma-4-e2b".into(),
            download_urls: vec![
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf".into(),
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf".into(),
            ],
        });

        // 4. LiquidAI LFM2.5-8B-A1B MoE
        let (lfm_path, lfm_ready) = resolve_first(
            &[
                models_dir
                    .join("lfm2.5-8b-a1b")
                    .join("LFM2.5-8B-A1B-Q4_K_M.gguf"),
                lms_root
                    .join("LiquidAI")
                    .join("LFM2.5-8B-A1B-GGUF")
                    .join("LFM2.5-8B-A1B-Q4_K_M.gguf"),
            ],
            500_000_000,
        );
        seen_paths.insert(lfm_path.clone());
        list.push(ModelSpec {
            id: "lfm2.5-8b-a1b".into(),
            name: "LFM2.5-8B-A1B".into(),
            subtitle: "8.5B MoE (1B Active) • High-TPS Sparse MoE".into(),
            arch_badge: "MoE 1B Active • Ultra-Fast Decode".into(),
            path: lfm_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 4.80,
            active_params: "1.0B / 8.5B".into(),
            ready: lfm_ready,
            download_cmd: "download-models.bat lfm2.5-8b-a1b".into(),
            download_urls: vec![
                "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf".into(),
            ],
        });

        // 5. Qwen3.5-4B
        let (q35_4b_path, q35_4b_ready) = resolve_first(
            &[
                models_dir.join("qwen3.5-4b").join("Qwen3.5-4B-Q4_K_M.gguf"),
                lms_root
                    .join("lmstudio-community")
                    .join("Qwen3.5-4B-GGUF")
                    .join("Qwen3.5-4B-Q4_K_M.gguf"),
            ],
            500_000_000,
        );
        seen_paths.insert(q35_4b_path.clone());
        list.push(ModelSpec {
            id: "qwen3.5-4b".into(),
            name: "Qwen3.5-4B".into(),
            subtitle: "4.2B Hybrid Linear/Full Attention • Coding & Reasoning".into(),
            arch_badge: "Qwen3.5 4B Hybrid".into(),
            path: q35_4b_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 2.52,
            active_params: "4.2B".into(),
            ready: q35_4b_ready,
            download_cmd: "download-models.bat qwen3.5-4b".into(),
            download_urls: vec![
                "https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf".into(),
            ],
        });

        // 6. Phi-4-Mini-Reasoning
        let (phi4_path, phi4_ready) = resolve_first(
            &[
                models_dir
                    .join("phi4-mini-reasoning")
                    .join("Phi-4-mini-reasoning-Q4_K_M.gguf"),
                lms_root
                    .join("lmstudio-community")
                    .join("Phi-4-mini-reasoning-GGUF")
                    .join("Phi-4-mini-reasoning-Q4_K_M.gguf"),
            ],
            500_000_000,
        );
        seen_paths.insert(phi4_path.clone());
        list.push(ModelSpec {
            id: "phi4-mini-reasoning".into(),
            name: "Phi-4-Mini-R".into(),
            subtitle: "3.8B • Microsoft Phi-4 Math & Formal Logic".into(),
            arch_badge: "3.8B Math/Logic Specialist".into(),
            path: phi4_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 2.32,
            active_params: "3.8B".into(),
            ready: phi4_ready,
            download_cmd: "download-models.bat phi4-mini-reasoning".into(),
            download_urls: vec![
                "https://huggingface.co/lmstudio-community/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf".into(),
            ],
        });

        // 7. Ministral-3-3B-Instruct-2512
        let min3_path = models_dir
            .join("ministral-3-3b")
            .join("Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf");
        let min3_ready = is_complete_gguf(&min3_path, 500_000_000);
        seen_paths.insert(min3_path.clone());
        list.push(ModelSpec {
            id: "ministral-3-3b".into(),
            name: "Ministral-3-3B".into(),
            subtitle: "3.0B • Mistral Fast Agentic Instruct & JSON".into(),
            arch_badge: "3.0B Fast Agentic Instruct".into(),
            path: min3_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 2.04,
            active_params: "3.0B".into(),
            ready: min3_ready,
            download_cmd: "download-models.bat ministral-3-3b".into(),
            download_urls: vec![
                "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf".into(),
            ],
        });

        // 8. LiquidAI LFM3-1.7B Q8_0
        let (lfm3_path, lfm3_ready) = resolve_first(
            &[
                models_dir.join("lfm3-1.7b").join("LFM3-1.7B-Q8_0.gguf"),
                lms_root
                    .join("LiquidAI")
                    .join("LFM3-1.7B-GGUF")
                    .join("LFM3-1.7B-Q8_0.gguf"),
            ],
            300_000_000,
        );
        seen_paths.insert(lfm3_path.clone());
        list.push(ModelSpec {
            id: "lfm3-1.7b".into(),
            name: "LFM3-1.7B".into(),
            subtitle: "1.7B Q8_0 • 8-Bit Precision Instant Response".into(),
            arch_badge: "1.7B Q8_0 Instant".into(),
            path: lfm3_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 1.72,
            active_params: "1.7B".into(),
            ready: lfm3_ready,
            download_cmd: "download-models.bat lfm3-1.7b".into(),
            download_urls: vec![
                "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q8_0.gguf".into(),
            ],
        });

        // 9. Qwen3.5-2B UD-Q4_K_XL
        let q35_2b_path = models_dir
            .join("qwen3.5-2b")
            .join("Qwen3.5-2B-UD-Q4_K_XL.gguf");
        let q35_2b_ready = is_complete_gguf(&q35_2b_path, 300_000_000);
        seen_paths.insert(q35_2b_path.clone());
        list.push(ModelSpec {
            id: "qwen3.5-2b".into(),
            name: "Qwen3.5-2B".into(),
            subtitle: "2.0B Hybrid UD-Q4_K_XL • Maximum Speed Compact".into(),
            arch_badge: "2.0B Ultra-Fast Hybrid".into(),
            path: q35_2b_path,
            ple_path: None,
            dflash_path: None,
            mtp_draft_path: None,
            mmproj_path: None,
            supports_native_mtp: false,
            supports_dflash2: false,
            supports_ple_lazy: false,
            requires_fa_off_for_mtp: false,
            size_gib: 1.25,
            active_params: "2.0B".into(),
            ready: q35_2b_ready,
            download_cmd: "download-models.bat qwen3.5-2b".into(),
            download_urls: vec![
                "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-Q4_K_XL.gguf".into(),
            ],
        });

        // 10. Universal Auto-Discovery for ANY custom user-dropped .gguf files inside models/
        if models_dir.exists() {
            let mut extra_ggufs = Vec::new();
            collect_custom_ggufs(&models_dir, &mut extra_ggufs);
            for p in extra_ggufs {
                if seen_paths.contains(&p) {
                    continue;
                }
                let fname = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                let low = fname.to_ascii_lowercase();
                if low.starts_with("mtp-")
                    || low.starts_with("dflash-")
                    || low.starts_with("mmproj-")
                    || low.contains("-00002-of-")
                    || low.contains("-00003-of-")
                    || low.contains("engram")
                {
                    continue;
                }
                if !is_complete_gguf(&p, 50_000_000) {
                    continue;
                }
                // Check sibling files in same folder for companion mtp-*.gguf or dflash-*.gguf
                let mut sibling_mtp: Option<PathBuf> = None;
                let mut sibling_dflash: Option<PathBuf> = None;
                if let Some(parent) = p.parent() {
                    if let Ok(entries) = std::fs::read_dir(parent) {
                        for e in entries.flatten() {
                            let sp = e.path();
                            let sn = sp
                                .file_name()
                                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                                .unwrap_or_default();
                            if sn.starts_with("mtp-") && sn.ends_with(".gguf") && is_complete_gguf(&sp, 5_000_000) {
                                sibling_mtp = Some(sp);
                            } else if sn.starts_with("dflash-") && sn.ends_with(".gguf") && is_complete_gguf(&sp, 5_000_000) {
                                sibling_dflash = Some(sp);
                            }
                        }
                    }
                }
                let has_builtin_mtp = low.contains("-mtp") || sibling_mtp.is_some();
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "custom".into());
                let id = stem.to_ascii_lowercase().replace(' ', "-");
                let sz = file_gib(&p);
                list.push(ModelSpec {
                    id,
                    name: stem,
                    subtitle: format!("Custom Local GGUF ({sz:.2} GiB)"),
                    arch_badge: if has_builtin_mtp {
                        "Custom GGUF + MTP".into()
                    } else {
                        "Custom Local GGUF".into()
                    },
                    path: p,
                    ple_path: None,
                    dflash_path: sibling_dflash.clone(),
                    mtp_draft_path: sibling_mtp,
                    mmproj_path: None,
                    supports_native_mtp: has_builtin_mtp,
                    supports_dflash2: sibling_dflash.is_some(),
                    supports_ple_lazy: low.contains("00001-of-00002"),
                    requires_fa_off_for_mtp: false,
                    size_gib: sz,
                    active_params: format!("{sz:.1} GiB"),
                    ready: true,
                    download_cmd: String::new(),
                    download_urls: Vec::new(),
                });
            }
        }

        list
    }

    pub fn read_download_status(&self) -> Option<DownloadStatus> {
        let p = self.root_dir.join("models").join("download_status.json");
        let txt = std::fs::read_to_string(p).ok()?;
        serde_json::from_str::<DownloadStatus>(&txt).ok()
    }

    async fn push_log(&self, line: String) {
        let mut logs = self.logs.write().await;
        if logs.len() >= 200 {
            logs.pop_front();
        }
        logs.push_back(line);
    }

    pub async fn apply_config_and_restart(
        self: &Arc<Self>,
        new_cfg: EngineConfig,
        pinned_by_user: bool,
    ) -> Result<(), String> {
        let _guard = self.restart_lock.lock().await;
        if pinned_by_user {
            *self.user_pinned_model.write().await = true;
        }
        {
            let mut c = self.config.write().await;
            *c = new_cfg;
        }
        self.spawn_backend_locked().await
    }

    pub async fn start_initial(self: &Arc<Self>) -> Result<(), String> {
        let _guard = self.restart_lock.lock().await;
        let res = self.spawn_backend_locked().await;

        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = mgr.fallback_notify.notified() => {}
                    _ = tokio::time::sleep(std::time::Duration::from_secs(4)) => {}
                }
                if mgr.needs_avx2_fallback.swap(false, Ordering::SeqCst) {
                    let mut cfg = mgr.config.read().await.clone();
                    cfg.backend = "avx2".to_string();
                    let _ = mgr.apply_config_and_restart(cfg, false).await;
                    continue;
                }
                if mgr.autotune.read().await.running {
                    continue;
                }
                let cur_id = mgr.config.read().await.model_id.clone();
                if cur_id == "none" {
                    let models = mgr.discover_models();
                    if let Some(first_ready) = models.iter().find(|m| m.ready) {
                        let _ = mgr.select_model_with_optimal_profile(&first_ready.id).await;
                    }
                }
            }
        });

        res
    }

    async fn spawn_backend_locked(self: &Arc<Self>) -> Result<(), String> {
        if let Some(mut existing) = self.child.lock().await.take() {
            let _ = existing.kill().await;
            let _ = existing.wait().await;
        }

        let cfg = self.config.read().await.clone();
        let models = self.discover_models();
        let model = models
            .iter()
            .find(|m| m.id == cfg.model_id && m.ready)
            .or_else(|| models.iter().find(|m| m.ready))
            .cloned();

        let Some(model) = model else {
            let mut t = self.telemetry.write().await;
            t.state = "DOWNLOADING".to_string();
            t.active_model_id = "none".to_string();
            t.active_model_name = "No Local Model Yet".to_string();
            t.active_subtitle = format!(
                "{} • Run download-models.bat or click Models",
                self.cpu_short
            );
            t.optimal_profile_active = false;
            t.optimal_profile_summary = "No models installed yet".to_string();
            t.last_error = Some(
                "No GGUF models downloaded yet. Run download-models.bat or click 'Models'."
                    .to_string(),
            );
            return Ok(());
        };

        {
            let mut c = self.config.write().await;
            c.model_id = model.id.clone();
        }

        // Check whether a benchmarked optimal profile exists on this machine for this model
        let (opt_active, opt_summary) = {
            let db = self.profiles_db.read().await;
            if let Some(sp) = db
                .machines
                .get(&self.hardware_id)
                .and_then(|hw| hw.models.get(&model.id))
            {
                let matches_saved = cfg.backend == sp.backend
                    && cfg.mtp_mode == sp.mtp_mode
                    && cfg.threads_decode == sp.threads_decode;
                if matches_saved {
                    (
                        true,
                        format!(
                            "★ Optimal Profile: {} ({:.1} R / {:.1} W tok/s)",
                            sp.best_setting, sp.best_read_tps, sp.best_write_tps
                        ),
                    )
                } else {
                    (
                        true,
                        format!(
                            "Manual Override (Saved Best: {} @ {:.1} W tok/s)",
                            sp.best_setting, sp.best_write_tps
                        ),
                    )
                }
            } else {
                (
                    false,
                    "Unbenchmarked on this PC • Click Auto-Tune to lock peak speed".to_string(),
                )
            }
        };

        let use_vulkan = cfg.backend == "vulkan" && self.gpu_info.available;
        let exe_path = if use_vulkan {
            self.root_dir
                .join("engine")
                .join("vulkan")
                .join("llama-server.exe")
        } else {
            self.root_dir
                .join("engine")
                .join("cpu")
                .join("llama-server.exe")
        };

        if !exe_path.exists() {
            let err = format!("Engine binary missing: {}", exe_path.display());
            let mut t = self.telemetry.write().await;
            t.state = "ERROR".to_string();
            t.last_error = Some(err.clone());
            return Err(err);
        }

        let mut use_fa_on = true;
        let mut spec_args: Vec<String> = Vec::new();

        let chip_mtp_tag = match cfg.mtp_mode.as_str() {
            "off" => "MTP OFF".to_string(),
            "dflash2" if model.supports_dflash2 => {
                if let Some(df) = &model.dflash_path {
                    spec_args.extend([
                        "--spec-type".into(),
                        "draft-dflash2".into(),
                        "-md".into(),
                        df.to_string_lossy().to_string(),
                        "--spec-draft-n-max".into(),
                        "4".into(),
                    ]);
                    "DFLASH2 4T".to_string()
                } else {
                    "MTP OFF".to_string()
                }
            }
            "mtp1" | "mtp2" | "mtp3" if model.supports_native_mtp => {
                let n = match cfg.mtp_mode.as_str() {
                    "mtp1" => "1",
                    "mtp2" => "2",
                    _ => {
                        if model.mtp_draft_path.is_some() {
                            "4"
                        } else {
                            "3"
                        }
                    }
                };
                if model.requires_fa_off_for_mtp {
                    use_fa_on = false;
                }
                if let Some(mtp_file) = &model.mtp_draft_path {
                    spec_args.extend(["-md".into(), mtp_file.to_string_lossy().to_string()]);
                }
                spec_args.extend([
                    "--spec-type".into(),
                    "draft-mtp".into(),
                    "--spec-draft-n-max".into(),
                    n.into(),
                ]);
                format!("MTP {n}")
            }
            "mtp1" | "mtp2" | "mtp3" | "ngram" | "dflash2" => {
                let n = match cfg.mtp_mode.as_str() {
                    "mtp1" => "2",
                    "mtp2" => "3",
                    _ => "4",
                };
                spec_args.extend([
                    "--spec-type".into(),
                    "ngram-mod".into(),
                    "--spec-draft-n-max".into(),
                    n.into(),
                ]);
                format!("NGRAM {n}")
            }
            _ => "MTP OFF".to_string(),
        };

        let mut args: Vec<String> = vec![
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.backend_port.to_string(),
            "-m".into(),
            model.path.to_string_lossy().to_string(),
            "-a".into(),
            model.id.clone(),
            "-c".into(),
            cfg.ctx_size.to_string(),
            "-np".into(),
            "2".into(),
            "-kvu".into(),
            "--cache-reuse".into(),
            "256".into(),
            "-t".into(),
            cfg.threads_decode.to_string(),
            "-tb".into(),
            cfg.threads_batch.to_string(),
            "--prio".into(),
            "2".into(),
            "--poll".into(),
            "50".into(),
            "-fa".into(),
            if use_fa_on { "on".into() } else { "off".into() },
            "-ctk".into(),
            "q8_0".into(),
            "-ctv".into(),
            "q8_0".into(),
            "--jinja".into(),
            "--metrics".into(),
            "--slots".into(),
            "--no-webui".into(),
        ];

        let shard1_gib = file_gib(&model.path);
        let vulkan_ngl: u32 = if use_vulkan {
            let mem_stats = crate::win_tuner::query_memory_stats();
            let usable_gib = if self.gpu_info.is_discrete {
                ((self.gpu_info.free_mib as f64) / 1024.0 - 1.3).max(2.0)
            } else {
                // Use actual BIOS dedicated UMA carveout minus 0.35 GiB headroom
                (mem_stats.uma_vram_dedicated_gib - 0.35).max(0.4)
            };
            if shard1_gib <= usable_gib + 0.15 {
                99
            } else {
                let ratio = (usable_gib / shard1_gib).clamp(0.05, 0.90);
                ((40.0 * ratio).floor() as u32).clamp(2, 38)
            }
        } else {
            0
        };

        if use_vulkan {
            args.extend(["-ngl".into(), vulkan_ngl.to_string()]);
        } else {
            args.extend(["-ngl".into(), "0".into(), "--repack".into()]);
        }

        if model.supports_ple_lazy {
            args.extend([
                "-lzm".into(),
                "on".into(),
                "-ot".into(),
                "per_layer_token_embd=CPU".into(),
            ]);
        }

        args.extend(spec_args);

        let chip_badge = if use_vulkan {
            if vulkan_ngl >= 99 {
                format!("Vulkan Full GPU • {chip_mtp_tag}")
            } else {
                format!("Vulkan {vulkan_ngl}L + AVX2 • {chip_mtp_tag}")
            }
        } else {
            format!(
                "AVX2 {}C/{}T • {chip_mtp_tag}",
                cfg.threads_decode, cfg.threads_batch
            )
        };

        {
            let mut t = self.telemetry.write().await;
            t.state = "STARTING".to_string();
            t.active_model_id = model.id.clone();
            t.active_model_name = model.name.clone();
            t.active_subtitle = format!("{} • {}", model.subtitle, self.cpu_short);
            t.active_chip_badge = chip_badge;
            t.optimal_profile_active = opt_active;
            t.optimal_profile_summary = opt_summary;
            t.active_cli_args = args.clone();
            t.last_error = None;
        }

        let mut cmd = Command::new(&exe_path);
        cmd.args(&args)
            .current_dir(exe_path.parent().unwrap_or(&self.root_dir))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            cmd.creation_flags(0x08000000);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn {}: {e}", exe_path.display()))?;

        let pid = child.id();
        if let (Some(pid_val), Some(job)) = (pid, &self.job_guard) {
            job.tune_and_attach_pid(pid_val);
        }

        if let Some(stderr) = child.stderr.take() {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    mgr.push_log(line).await;
                }
            });
        }
        if let Some(stdout) = child.stdout.take() {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    mgr.push_log(line).await;
                }
            });
        }

        {
            let mut t = self.telemetry.write().await;
            t.backend_pid = pid;
        }
        *self.child.lock().await = Some(child);

        let mgr_health = Arc::clone(self);
        let expected_pid = pid;
        tokio::spawn(async move {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
            while std::time::Instant::now() < deadline {
                if mgr_health.telemetry.read().await.backend_pid != expected_pid {
                    return;
                }
                if check_backend_ready(mgr_health.backend_port).await {
                    let mut t = mgr_health.telemetry.write().await;
                    if t.backend_pid == expected_pid && t.state == "STARTING" {
                        t.state = "READY".to_string();
                    }
                    return;
                }
                let exited_status = {
                    let mut guard = mgr_health.child.lock().await;
                    if let Some(ch) = guard.as_mut() {
                        if ch.id() == expected_pid {
                            ch.try_wait().ok().flatten()
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some(exit_code) = exited_status {
                    let was_vulkan = mgr_health.config.read().await.backend == "vulkan";
                    if was_vulkan {
                        mgr_health
                            .push_log(format!(
                                "[LLMtuner] Vulkan backend exited early ({exit_code}); auto-recovering on AVX2..."
                            ))
                            .await;
                        mgr_health.needs_avx2_fallback.store(true, Ordering::SeqCst);
                        mgr_health.fallback_notify.notify_one();
                    } else {
                        let mut t = mgr_health.telemetry.write().await;
                        t.state = "ERROR".to_string();
                        t.last_error = Some(format!(
                            "Engine process exited early ({exit_code}). Check /api/logs."
                        ));
                    }
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(350)).await;
            }
            let mut t = mgr_health.telemetry.write().await;
            if t.backend_pid == expected_pid && t.state == "STARTING" {
                t.state = "ERROR".to_string();
                t.last_error = Some("Engine startup timed out waiting for /health".to_string());
            }
        });

        Ok(())
    }

    pub async fn wait_until_ready(&self, max_wait_secs: u64) -> Result<(), String> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(max_wait_secs);
        while std::time::Instant::now() < deadline {
            if check_backend_ready(self.backend_port).await {
                let mut t = self.telemetry.write().await;
                if t.state == "STARTING" {
                    t.state = "READY".to_string();
                }
                return Ok(());
            }
            let st = self.telemetry.read().await.clone();
            if st.state == "ERROR" || st.active_model_id == "none" {
                return Err(st
                    .last_error
                    .unwrap_or_else(|| "Engine not ready".to_string()));
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        Err("Backend engine is still loading weights; try again in a few seconds.".to_string())
    }

    pub async fn update_timings_from_json(&self, val: &serde_json::Value) {
        let Some(timings) = val.get("timings") else {
            return;
        };
        let mut t = self.telemetry.write().await;

        if let Some(pp) = timings.get("prompt_per_second").and_then(|v| v.as_f64()) {
            if pp > 0.0 {
                t.read_tok_per_sec = (pp * 10.0).round() / 10.0;
            }
        }
        if let Some(pn) = timings.get("prompt_n").and_then(|v| v.as_u64()) {
            t.read_tokens = pn;
        }
        if let Some(pms) = timings.get("prompt_ms").and_then(|v| v.as_f64()) {
            t.read_seconds = ((pms / 1000.0) * 100.0).round() / 100.0;
        }

        if let Some(gp) = timings.get("predicted_per_second").and_then(|v| v.as_f64()) {
            if gp > 0.0 {
                t.write_tok_per_sec = (gp * 10.0).round() / 10.0;
            }
        }
        if let Some(gn) = timings.get("predicted_n").and_then(|v| v.as_u64()) {
            t.write_tokens = gn;
        }
        if let Some(gms) = timings.get("predicted_ms").and_then(|v| v.as_f64()) {
            t.write_seconds = ((gms / 1000.0) * 100.0).round() / 100.0;
        }

        let dn = timings.get("draft_n").and_then(|v| v.as_u64()).unwrap_or(0);
        let da = timings
            .get("draft_n_accepted")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        t.draft_total = dn;
        t.draft_accepted = da;
        if dn > 0 {
            let pct = ((da as f64) / (dn as f64)) * 100.0;
            t.mtp_accept_pct = (pct * 10.0).round() / 10.0;
            let steps = ((t.write_tokens.saturating_sub(da)).max(1)) as f64;
            t.mean_accept_len = (((t.write_tokens as f64) / steps) * 100.0).round() / 100.0;
        } else {
            t.mtp_accept_pct = 0.0;
            t.mean_accept_len = 1.0;
        }
    }
}

fn collect_custom_ggufs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_custom_ggufs(&p, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
}

fn is_complete_gguf(path: &Path, min_bytes: u64) -> bool {
    if !path.exists() {
        return false;
    }
    let parts_marker = PathBuf::from(format!("{}.parts.json", path.display()));
    if parts_marker.exists() {
        return false;
    }
    std::fs::metadata(path)
        .map(|m| m.len() >= min_bytes)
        .unwrap_or(false)
}

fn file_gib(path: &Path) -> f64 {
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) as f64;
    ((bytes / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0
}

async fn check_backend_ready(port: u16) -> bool {
    let Ok(Ok(mut stream)) = tokio::time::timeout(
        std::time::Duration::from_millis(400),
        TcpStream::connect(("127.0.0.1", port)),
    )
    .await
    else {
        return false;
    };

    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).await.is_err() {
        return false;
    }
    let mut buf = vec![0_u8; 512];
    let Ok(Ok(n)) = tokio::time::timeout(
        std::time::Duration::from_millis(400),
        stream.read(&mut buf),
    )
    .await
    else {
        return false;
    };
    let s = String::from_utf8_lossy(&buf[..n]);
    s.contains("200 OK") && s.contains("\"ok\"")
}
