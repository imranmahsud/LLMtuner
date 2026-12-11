use crate::engine::{EngineConfig, EngineManager};
use crate::profiles::execute_autotune;
use crate::simd_bench::{run_quick_silicon_bench, HardwareBenchResult};
use crate::win_tuner::query_memory_stats;
use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, Method, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{any, get, post},
    Json, Router,
};
use bytes::Bytes;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::RwLock;
use tokio_stream::wrappers::ReceiverStream;

const UI_HTML: &str = include_str!("ui.html");

pub struct AppState {
    pub engine: Arc<EngineManager>,
    pub hw_bench: RwLock<HardwareBenchResult>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(serve_ui))
        .route("/hud", get(serve_ui))
        .route("/index.html", get(serve_ui))
        .route("/sw.js", get(serve_kill_sw))
        .route("/service-worker.js", get(serve_kill_sw))
        .route("/health", get(serve_health))
        // Native llama.cpp compatibility endpoints (/props also purges stale cached llama-ui)
        .route("/props", get(llama_props_proxy))
        .route("/slots", get(llama_get_slots))
        .route("/metrics", get(llama_get_metrics))
        .route("/tokenize", post(llama_post_tokenize))
        .route("/detokenize", post(llama_post_detokenize))
        // LLMtuner Telemetry & Engine Control Plane
        .route("/api/status", get(api_status))
        .route("/api/config", post(api_update_config))
        .route("/api/autotune", post(api_start_autotune))
        .route("/api/bench", post(api_run_bench))
        .route("/api/logs", get(api_logs))
        // OpenAI-Compatible Endpoints (Codex, Cursor, Cline, Aider, OpenAI SDK, LangChain, CrewAI)
        .route("/v1/models", get(openai_models))
        .route("/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_raw_proxy_completions))
        .route("/v1/embeddings", post(openai_raw_proxy_embeddings))
        .route("/v1/responses", post(openai_responses_adapter))
        // Anthropic Messages-Compatible Endpoints (Claude Code, Anthropic SDK)
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        // Ollama-Compatible Endpoints (Ollama CLI / local harnesses)
        .route("/api/version", get(ollama_version))
        .route("/api/tags", get(ollama_tags))
        .route("/api/ps", get(ollama_ps))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .fallback(any(cors_preflight_or_404))
        .with_state(state)
}

fn with_cors(mut resp: Response) -> Response {
    let h = resp.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*".parse().unwrap());
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        "GET, POST, PUT, DELETE, OPTIONS".parse().unwrap(),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, OpenAI-Beta"
            .parse()
            .unwrap(),
    );
    resp
}

async fn cors_preflight_or_404(method: Method) -> Response {
    if method == Method::OPTIONS {
        with_cors((StatusCode::NO_CONTENT, "").into_response())
    } else {
        with_cors(
            (
                StatusCode::NOT_FOUND,
                Json(json!({"error": {"message": "Endpoint not found on LLMtuner gateway"}})),
            )
                .into_response(),
        )
    }
}

async fn serve_ui() -> Response {
    let mut resp = Html(UI_HTML).into_response();
    let h = resp.headers_mut();
    h.insert(
        header::CACHE_CONTROL,
        "no-store, no-cache, must-revalidate, max-age=0"
            .parse()
            .unwrap(),
    );
    h.insert(header::PRAGMA, "no-cache".parse().unwrap());
    h.insert(header::EXPIRES, "0".parse().unwrap());
    with_cors(resp)
}

async fn serve_kill_sw() -> Response {
    let js = "self.addEventListener('install', () => self.skipWaiting());\n\
              self.addEventListener('activate', (e) => {\n\
                e.waitUntil(\n\
                  caches.keys().then((ks) => Promise.all(ks.map((k) => caches.delete(k))))\n\
                    .then(() => self.registration.unregister())\n\
                    .then(() => self.clients.matchAll())\n\
                    .then((cs) => cs.forEach((c) => c.navigate('/hud')))\n\
                );\n\
              });\n";
    let mut resp = (StatusCode::OK, js).into_response();
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        "application/javascript; charset=utf-8".parse().unwrap(),
    );
    h.insert(
        header::CACHE_CONTROL,
        "no-store, no-cache, must-revalidate, max-age=0"
            .parse()
            .unwrap(),
    );
    h.insert(
        header::HeaderName::from_static("clear-site-data"),
        "\"cache\", \"storage\"".parse().unwrap(),
    );
    with_cors(resp)
}

async fn backend_get_raw(port: u16, path: &str) -> Result<(StatusCode, String, Vec<u8>), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| format!("Backend connect error: {e}"))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| e.to_string())?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);
    let mut chunked = false;
    let mut clen: Option<usize> = None;
    let mut ctype = "application/json".to_string();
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
        } else if low.starts_with("content-type:") {
            if let Some(v) = hl.split(':').nth(1) {
                ctype = v.trim().to_string();
            }
        }
    }
    let body = read_full_http_body(chunked, clen, reader).await?;
    Ok((
        StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
        ctype,
        body,
    ))
}

async fn llama_props_proxy(State(st): State<Arc<AppState>>) -> Response {
    let mut resp = match backend_get_raw(st.engine.backend_port, "/props").await {
        Ok((code, ctype, bytes)) => {
            let mut r = (code, bytes).into_response();
            if let Ok(ct) = ctype.parse() {
                r.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            r
        }
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": e}})),
        )
            .into_response(),
    };
    // Purge any stale cached llama-ui index.html in Chrome for 127.0.0.1:8080
    resp.headers_mut().insert(
        header::HeaderName::from_static("clear-site-data"),
        "\"cache\"".parse().unwrap(),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        "no-store, no-cache, must-revalidate".parse().unwrap(),
    );
    with_cors(resp)
}

async fn llama_get_slots(State(st): State<Arc<AppState>>) -> Response {
    match backend_get_raw(st.engine.backend_port, "/slots").await {
        Ok((code, ctype, bytes)) => {
            let mut r = (code, bytes).into_response();
            if let Ok(ct) = ctype.parse() {
                r.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            with_cors(r)
        }
        Err(e) => with_cors(
            (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response(),
        ),
    }
}

async fn llama_get_metrics(State(st): State<Arc<AppState>>) -> Response {
    match backend_get_raw(st.engine.backend_port, "/metrics").await {
        Ok((code, ctype, bytes)) => {
            let mut r = (code, bytes).into_response();
            if let Ok(ct) = ctype.parse() {
                r.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            with_cors(r)
        }
        Err(e) => with_cors((StatusCode::BAD_GATEWAY, e).into_response()),
    }
}

async fn llama_post_tokenize(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    match backend_post_json(&st.engine, "/tokenize", &body).await {
        Ok((status, val)) => with_cors((status, Json(val)).into_response()),
        Err(e) => with_cors((StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response()),
    }
}

async fn llama_post_detokenize(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    match backend_post_json(&st.engine, "/detokenize", &body).await {
        Ok((status, val)) => with_cors((status, Json(val)).into_response()),
        Err(e) => with_cors((StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response()),
    }
}

async fn serve_health(State(st): State<Arc<AppState>>) -> Response {
    let telem = st.engine.telemetry.read().await.clone();
    with_cors(
        Json(json!({
            "status": if telem.state == "READY" || telem.state == "READING" || telem.state == "WRITING" { "ok" } else { telem.state.as_str() },
            "state": telem.state,
            "model": telem.active_model_id,
        }))
        .into_response(),
    )
}

async fn api_status(State(st): State<Arc<AppState>>) -> Response {
    let cfg = st.engine.config.read().await.clone();
    let telem = st.engine.telemetry.read().await.clone();
    let models = st.engine.discover_models();
    let dl = st.engine.read_download_status();
    let mem = query_memory_stats();
    let hw = st.hw_bench.read().await.clone();
    let autotune = st.engine.autotune.read().await.clone();
    let profiles_db = st.engine.profiles_db.read().await.clone();

    with_cors(
        Json(json!({
            "hardware_id": st.engine.hardware_id,
            "config": cfg,
            "telemetry": telem,
            "models": models,
            "download": dl,
            "memory": mem,
            "hardware": hw,
            "autotune": autotune,
            "profiles": profiles_db,
        }))
        .into_response(),
    )
}

async fn api_logs(State(st): State<Arc<AppState>>) -> Response {
    let logs: Vec<String> = st.engine.logs.read().await.iter().cloned().collect();
    with_cors(Json(json!({ "logs": logs })).into_response())
}

async fn api_run_bench(State(st): State<Arc<AppState>>) -> Response {
    let res = tokio::task::spawn_blocking(run_quick_silicon_bench)
        .await
        .unwrap_or_else(|_| run_quick_silicon_bench());
    *st.hw_bench.write().await = res.clone();
    with_cors(Json(res).into_response())
}

#[derive(serde::Deserialize)]
struct ConfigPatch {
    model_id: Option<String>,
    auto_profile: Option<bool>,
    backend: Option<String>,
    mtp_mode: Option<String>,
    ctx_size: Option<u32>,
    threads_decode: Option<u32>,
    threads_batch: Option<u32>,
}

async fn api_update_config(
    State(st): State<Arc<AppState>>,
    Json(patch): Json<ConfigPatch>,
) -> Response {
    if st.engine.autotune.read().await.running {
        return with_cors(
            (
                StatusCode::CONFLICT,
                Json(json!({"ok": false, "error": "Auto-Tune benchmark is currently running; wait for it to finish."})),
            )
                .into_response(),
        );
    }

    let has_manual_overrides = patch.backend.is_some()
        || patch.mtp_mode.is_some()
        || patch.ctx_size.is_some()
        || patch.threads_decode.is_some()
        || patch.threads_batch.is_some();

    // When user selects a model from dropdown (or requests auto_profile), automatically load its fastest saved setup!
    if let Some(ref mid) = patch.model_id {
        if patch.auto_profile.unwrap_or(!has_manual_overrides) {
            return match st.engine.select_model_with_optimal_profile(mid).await {
                Ok(applied_cfg) => with_cors(
                    Json(json!({"ok": true, "auto_profile": true, "config": applied_cfg}))
                        .into_response(),
                ),
                Err(e) => with_cors(
                    (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"ok": false, "error": e})),
                    )
                        .into_response(),
                ),
            };
        }
    }

    let mut cfg: EngineConfig = st.engine.config.read().await.clone();
    let mut pinned = false;
    if let Some(m) = patch.model_id {
        if m != cfg.model_id {
            pinned = true;
        }
        cfg.model_id = m;
    }
    if let Some(b) = patch.backend {
        cfg.backend = b;
    }
    if let Some(mtp) = patch.mtp_mode {
        cfg.mtp_mode = mtp;
    }
    if let Some(c) = patch.ctx_size {
        cfg.ctx_size = c.clamp(2048, 131072);
    }
    if let Some(td) = patch.threads_decode {
        cfg.threads_decode = td.clamp(1, 64);
    }
    if let Some(tb) = patch.threads_batch {
        cfg.threads_batch = tb.clamp(1, 128);
    }

    match st.engine.apply_config_and_restart(cfg.clone(), pinned).await {
        Ok(()) => with_cors(Json(json!({"ok": true, "config": cfg})).into_response()),
        Err(e) => with_cors(
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"ok": false, "error": e})),
            )
                .into_response(),
        ),
    }
}

#[derive(serde::Deserialize)]
struct AutotuneRequest {
    target: Option<String>,
}

async fn api_start_autotune(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AutotuneRequest>,
) -> Response {
    if st.engine.autotune.read().await.running {
        return with_cors(
            (
                StatusCode::CONFLICT,
                Json(json!({"ok": false, "error": "Auto-Tune is already running."})),
            )
                .into_response(),
        );
    }
    let target = req
        .target
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "current".to_string());
    let resolved_target = if target == "current" {
        st.engine.config.read().await.model_id.clone()
    } else {
        target
    };
    let eng = Arc::clone(&st.engine);
    let ret_target = resolved_target.clone();
    tokio::spawn(async move {
        let _ = execute_autotune(eng, resolved_target).await;
    });
    with_cors(Json(json!({"ok": true, "target": ret_target})).into_response())
}

// ============================================================================
// OpenAI Compatible API (/v1/models, /v1/chat/completions, /v1/responses, ...)
// ============================================================================

async fn openai_models(State(st): State<Arc<AppState>>) -> Response {
    let models = st.engine.discover_models();
    let active_id = st.engine.config.read().await.model_id.clone();
    let mut data: Vec<Value> = Vec::new();

    for m in &models {
        if m.ready {
            data.push(json!({
                "id": m.id,
                "object": "model",
                "created": 1765000000,
                "owned_by": "LLMtuner-local",
                "active": m.id == active_id,
                "meta": {
                    "name": m.name,
                    "size_gib": m.size_gib,
                    "active_params": m.active_params,
                }
            }));
        }
    }
    // Alias "default" and common Claude/GPT model names so zero-config harnesses work seamlessly
    data.push(json!({
        "id": "default",
        "object": "model",
        "created": 1765000000,
        "owned_by": "LLMtuner-local",
        "active": true
    }));

    with_cors(Json(json!({ "object": "list", "data": data })).into_response())
}

fn sanitize_messages_for_text_model(body: &mut Value) {
    let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for msg in msgs.iter_mut() {
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()).cloned() else {
            continue;
        };
        let mut texts = Vec::new();
        let mut had_image = false;
        for p in parts {
            let ptype = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if ptype == "text" || ptype == "input_text" {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    if !t.is_empty() {
                        texts.push(t.to_string());
                    }
                }
            } else if ptype == "image_url" || ptype == "image" || ptype == "input_image" {
                had_image = true;
            }
        }
        if had_image {
            if texts.is_empty() {
                texts.push("[image omitted — local model is text-only]".to_string());
            } else {
                texts.push("[image omitted — local model is text-only]".to_string());
            }
            if let Some(mobj) = msg.as_object_mut() {
                mobj.insert("content".to_string(), Value::String(texts.join("\n")));
            }
        }
    }
}

async fn openai_chat_completions(
    State(st): State<Arc<AppState>>,
    _headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    if let Some(req_model) = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
    {
        let clean_id = req_model
            .strip_prefix("llmtuner/")
            .unwrap_or(&req_model)
            .to_string();
        let cur_active = st.engine.config.read().await.model_id.clone();
        if clean_id != "default" && clean_id != cur_active {
            let is_known_ready = st
                .engine
                .discover_models()
                .iter()
                .any(|m| m.id == clean_id && m.ready);
            if is_known_ready {
                let _ = st.engine.select_model_with_optimal_profile(&clean_id).await;
            }
        }
    }

    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": e, "type": "engine_loading"}})),
            )
                .into_response(),
        );
    }

    let active_id = st.engine.config.read().await.model_id.clone();
    sanitize_messages_for_text_model(&mut body);
    let is_stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".to_string(), Value::String(active_id));
        obj.insert("timings_per_token".to_string(), Value::Bool(true));
        if !obj.contains_key("max_tokens") {
            if let Some(mct) = obj.get("max_completion_tokens").cloned() {
                obj.insert("max_tokens".to_string(), mct);
            }
        }
        if is_stream {
            let mut so = obj
                .remove("stream_options")
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            so.insert("include_usage".to_string(), Value::Bool(true));
            obj.insert("stream_options".to_string(), Value::Object(so));
        }

        // Apply recommended Qwen4 / Qwen3.5 sampling & normalize reasoning_effort
        let raw_effort = obj
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(|s| s.to_ascii_lowercase());
        let think_on = obj
            .get("chat_template_kwargs")
            .and_then(|k| k.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .or_else(|| raw_effort.as_deref().map(|s| s != "off" && s != "none"))
            .unwrap_or(false);
        let effort_val = match raw_effort.as_deref() {
            Some("off") | Some("none") => "off",
            Some("minimal") | Some("low") => "low",
            Some("medium") | Some("high") => "high",
            Some("xhigh") | Some("max") | Some("ultra") => "xhigh",
            _ => {
                if think_on {
                    "high"
                } else {
                    "off"
                }
            }
        };
        obj.insert(
            "reasoning_effort".to_string(),
            Value::String(effort_val.to_string()),
        );
        let mut ctk = obj
            .remove("chat_template_kwargs")
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        ctk.entry("enable_thinking".to_string())
            .or_insert(Value::Bool(think_on));
        ctk.insert(
            "reasoning_effort".to_string(),
            Value::String(effort_val.to_string()),
        );
        obj.insert("chat_template_kwargs".to_string(), Value::Object(ctk));

        if !obj.contains_key("temperature") {
            obj.insert(
                "temperature".to_string(),
                json!(if think_on { 1.0 } else { 0.7 }),
            );
        }
        if !obj.contains_key("top_p") {
            obj.insert(
                "top_p".to_string(),
                json!(if think_on { 0.95 } else { 0.80 }),
            );
        }
        if !obj.contains_key("top_k") {
            obj.insert("top_k".to_string(), json!(20));
        }
    }

    if is_stream {
        proxy_sse_with_telemetry(Arc::clone(&st.engine), "/v1/chat/completions", &body).await
    } else {
        match backend_post_json(&st.engine, "/v1/chat/completions", &body).await {
            Ok((status, val)) => with_cors((status, Json(val)).into_response()),
            Err(e) => with_cors(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": {"message": e}})),
                )
                    .into_response(),
            ),
        }
    }
}

async fn openai_raw_proxy_completions(
    State(st): State<Arc<AppState>>,
    Json(mut body): Json<Value>,
) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
        );
    }
    if let Some(obj) = body.as_object_mut() {
        obj.insert("timings_per_token".to_string(), Value::Bool(true));
    }
    let is_stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if is_stream {
        proxy_sse_with_telemetry(Arc::clone(&st.engine), "/v1/completions", &body).await
    } else {
        match backend_post_json(&st.engine, "/v1/completions", &body).await {
            Ok((status, val)) => with_cors((status, Json(val)).into_response()),
            Err(e) => with_cors(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": {"message": e}})),
                )
                    .into_response(),
            ),
        }
    }
}

async fn openai_raw_proxy_embeddings(
    State(st): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
        );
    }
    match backend_post_json(&st.engine, "/v1/embeddings", &body).await {
        Ok((status, val)) => with_cors((status, Json(val)).into_response()),
        Err(e) => with_cors(
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
        ),
    }
}

// OpenAI Responses API (/v1/responses) adapter for newer Codex CLI / Agents SDK harnesses
async fn openai_responses_adapter(
    State(st): State<Arc<AppState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
        );
    }

    let mut messages = Vec::new();
    if let Some(inst) = req.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            messages.push(json!({"role": "system", "content": inst}));
        }
    }
    if let Some(inp) = req.get("input") {
        if let Some(s) = inp.as_str() {
            messages.push(json!({"role": "user", "content": s}));
        } else if let Some(arr) = inp.as_array() {
            for item in arr {
                let role = item
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user");
                let content = if let Some(cs) = item.get("content").and_then(|v| v.as_str()) {
                    cs.to_string()
                } else if let Some(carr) = item.get("content").and_then(|v| v.as_array()) {
                    carr.iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                };
                messages.push(json!({"role": role, "content": content}));
            }
        }
    }

    let active_id = st.engine.config.read().await.model_id.clone();
    let mut chat_req = json!({
        "model": active_id,
        "messages": messages,
        "stream": false,
        "timings_per_token": true,
        "reasoning_effort": "off",
        "chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": "off"
        }
    });
    if let Some(mt) = req.get("max_output_tokens") {
        chat_req["max_tokens"] = mt.clone();
    }
    if let Some(temp) = req.get("temperature") {
        chat_req["temperature"] = temp.clone();
    }

    match backend_post_json(&st.engine, "/v1/chat/completions", &chat_req).await {
        Ok((_, val)) => {
            let text = val
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let usage = val.get("usage").cloned().unwrap_or_else(|| json!({}));
            let resp = json!({
                "id": "resp_llmtuner_1",
                "object": "response",
                "status": "completed",
                "model": active_id,
                "output": [{
                    "type": "message",
                    "id": "msg_llmtuner_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": text,
                        "annotations": []
                    }]
                }],
                "output_text": text,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
                    "output_tokens": usage.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
                    "total_tokens": usage.get("total_tokens").and_then(|v| v.as_u64()).unwrap_or(0),
                }
            });
            with_cors(Json(resp).into_response())
        }
        Err(e) => with_cors(
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": e}})),
            )
                .into_response(),
        ),
    }
}

// ============================================================================
// Anthropic Messages API (/v1/messages) for Claude Code & Anthropic SDKs
// ============================================================================

async fn anthropic_count_tokens(Json(req): Json<Value>) -> Response {
    let raw = serde_json::to_string(&req).unwrap_or_default();
    let approx = ((raw.len() as u64) / 4).max(1);
    with_cors(Json(json!({ "input_tokens": approx })).into_response())
}

fn anthropic_to_openai_request(req: &Value, active_model: &str, force_stream: bool) -> Value {
    let mut oai_msgs: Vec<Value> = Vec::new();

    if let Some(sys) = req.get("system") {
        if let Some(s) = sys.as_str() {
            if !s.is_empty() {
                oai_msgs.push(json!({"role": "system", "content": s}));
            }
        } else if let Some(arr) = sys.as_array() {
            let joined = arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            if !joined.is_empty() {
                oai_msgs.push(json!({"role": "system", "content": joined}));
            }
        }
    }

    if let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
                oai_msgs.push(json!({"role": role, "content": s}));
            } else if let Some(blocks) = m.get("content").and_then(|v| v.as_array()) {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(String, String)> = Vec::new();

                for b in blocks {
                    let btype = b.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_1")
                                .to_string();
                            let name = b
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool")
                                .to_string();
                            let input_str = serde_json::to_string(
                                b.get("input").unwrap_or(&json!({})),
                            )
                            .unwrap_or_else(|_| "{}".to_string());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": input_str }
                            }));
                        }
                        "tool_result" => {
                            let tid = b
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_1")
                                .to_string();
                            let tcontent = if let Some(cs) =
                                b.get("content").and_then(|v| v.as_str())
                            {
                                cs.to_string()
                            } else if let Some(ca) = b.get("content").and_then(|v| v.as_array()) {
                                ca.iter()
                                    .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            } else {
                                String::new()
                            };
                            tool_results.push((tid, tcontent));
                        }
                        _ => {}
                    }
                }

                if role == "assistant" && !tool_calls.is_empty() {
                    oai_msgs.push(json!({
                        "role": "assistant",
                        "content": if text_parts.is_empty() { Value::Null } else { Value::String(text_parts.join("\n")) },
                        "tool_calls": tool_calls
                    }));
                } else if !text_parts.is_empty() {
                    oai_msgs.push(json!({"role": role, "content": text_parts.join("\n")}));
                }

                for (tid, tc) in tool_results {
                    oai_msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": tc
                    }));
                }
            }
        }
    }

    let thinking_enabled = req
        .pointer("/thinking/type")
        .and_then(|v| v.as_str())
        .map(|t| t == "enabled")
        .unwrap_or(false);

    let effort = if thinking_enabled { "high" } else { "off" };
    let mut out = json!({
        "model": active_model,
        "messages": oai_msgs,
        "stream": force_stream,
        "timings_per_token": true,
        "reasoning_effort": effort,
        "chat_template_kwargs": {
            "enable_thinking": thinking_enabled,
            "reasoning_effort": effort
        }
    });

    if force_stream {
        out["stream_options"] = json!({"include_usage": true});
    }
    if let Some(mt) = req.get("max_tokens") {
        out["max_tokens"] = mt.clone();
    }
    if let Some(temp) = req.get("temperature") {
        out["temperature"] = temp.clone();
    }
    if let Some(tp) = req.get("top_p") {
        out["top_p"] = tp.clone();
    }

    if let Some(tools) = req.get("tools").and_then(|v| v.as_array()) {
        let oai_tools: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?;
                let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
                let schema = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                Some(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema
                    }
                }))
            })
            .collect();
        if !oai_tools.is_empty() {
            out["tools"] = Value::Array(oai_tools);
        }
    }

    out
}

async fn anthropic_messages(
    State(st): State<Arc<AppState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"type": "error", "error": {"type": "overloaded_error", "message": e}})),
            )
                .into_response(),
        );
    }

    let req_model = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4-35b-a3b")
        .to_string();
    let is_stream = req
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let active_id = st.engine.config.read().await.model_id.clone();
    let oai_body = anthropic_to_openai_request(&req, &active_id, is_stream);

    if !is_stream {
        match backend_post_json(&st.engine, "/v1/chat/completions", &oai_body).await {
            Ok((_, val)) => {
                let msg = val.pointer("/choices/0/message").cloned().unwrap_or_else(|| json!({}));
                let mut content_blocks: Vec<Value> = Vec::new();
                if let Some(rc) = msg
                    .get("reasoning_content")
                    .or_else(|| msg.get("reasoning"))
                    .and_then(|v| v.as_str())
                {
                    if !rc.is_empty() {
                        content_blocks.push(json!({"type": "thinking", "thinking": rc}));
                    }
                }
                if let Some(txt) = msg.get("content").and_then(|v| v.as_str()) {
                    if !txt.is_empty() || content_blocks.is_empty() {
                        content_blocks.push(json!({"type": "text", "text": txt}));
                    }
                }
                let mut stop_reason = "end_turn";
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    if !tcs.is_empty() {
                        stop_reason = "tool_use";
                    }
                    for tc in tcs {
                        let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_1");
                        let name = tc
                            .pointer("/function/name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("tool");
                        let args_str = tc
                            .pointer("/function/arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}");
                        let parsed_input: Value =
                            serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
                        content_blocks.push(json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": parsed_input
                        }));
                    }
                }

                let in_tok = val
                    .pointer("/usage/prompt_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let out_tok = val
                    .pointer("/usage/completion_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);

                let resp = json!({
                    "id": "msg_llmtuner_01",
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": in_tok,
                        "output_tokens": out_tok
                    }
                });
                with_cors(Json(resp).into_response())
            }
            Err(e) => with_cors(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"type": "error", "error": {"type": "api_error", "message": e}})),
                )
                    .into_response(),
            ),
        }
    } else {
        stream_anthropic_sse(Arc::clone(&st.engine), oai_body, req_model).await
    }
}

async fn stream_anthropic_sse(
    engine: Arc<EngineManager>,
    oai_body: Value,
    req_model: String,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        mark_reading(&engine).await;
        let Ok(mut lines_rx) = open_backend_sse_lines(Arc::clone(&engine), "/v1/chat/completions", &oai_body).await else {
            mark_ready(&engine).await;
            return;
        };

        let start_ev = json!({
            "type": "message_start",
            "message": {
                "id": "msg_llmtuner_stream",
                "type": "message",
                "role": "assistant",
                "model": req_model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        });
        let _ = send_anthropic_event(&tx, "message_start", &start_ev).await;

        let mut cur_block_idx: Option<usize> = None;
        let mut cur_block_kind = ""; // "thinking" | "text" | "tool_use"
        let mut next_idx: usize = 0;
        let mut saw_tool_call = false;
        let mut out_tokens: u64 = 0;
        let mut first_token = true;

        while let Some(line) = lines_rx.recv().await {
            let trimmed = line.trim();
            if !trimmed.starts_with("data:") {
                continue;
            }
            let payload = trimmed.trim_start_matches("data:").trim();
            if payload == "[DONE]" {
                break;
            }
            let Ok(val) = serde_json::from_str::<Value>(payload) else {
                continue;
            };

            engine.update_timings_from_json(&val).await;
            if let Some(ct) = val
                .pointer("/usage/completion_tokens")
                .and_then(|v| v.as_u64())
            {
                out_tokens = ct;
            }

            let Some(delta) = val.pointer("/choices/0/delta") else {
                continue;
            };

            if first_token {
                first_token = false;
                mark_writing(&engine).await;
            }

            // 1. Reasoning / thinking delta
            if let Some(rc) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                if !rc.is_empty() {
                    if cur_block_kind != "thinking" {
                        if let Some(idx) = cur_block_idx.take() {
                            let _ = send_anthropic_event(
                                &tx,
                                "content_block_stop",
                                &json!({"type": "content_block_stop", "index": idx}),
                            )
                            .await;
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        cur_block_idx = Some(idx);
                        cur_block_kind = "thinking";
                        let _ = send_anthropic_event(
                            &tx,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "thinking", "thinking": ""}
                            }),
                        )
                        .await;
                    }
                    if let Some(idx) = cur_block_idx {
                        let _ = send_anthropic_event(
                            &tx,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": rc}
                            }),
                        )
                        .await;
                    }
                }
            }

            // 2. Text delta
            if let Some(txt) = delta.get("content").and_then(|v| v.as_str()) {
                if !txt.is_empty() {
                    if cur_block_kind != "text" {
                        if let Some(idx) = cur_block_idx.take() {
                            let _ = send_anthropic_event(
                                &tx,
                                "content_block_stop",
                                &json!({"type": "content_block_stop", "index": idx}),
                            )
                            .await;
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        cur_block_idx = Some(idx);
                        cur_block_kind = "text";
                        let _ = send_anthropic_event(
                            &tx,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "text", "text": ""}
                            }),
                        )
                        .await;
                    }
                    if let Some(idx) = cur_block_idx {
                        let _ = send_anthropic_event(
                            &tx,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "text_delta", "text": txt}
                            }),
                        )
                        .await;
                    }
                }
            }

            // 3. Tool call deltas
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    saw_tool_call = true;
                    if let Some(fname) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
                        if let Some(idx) = cur_block_idx.take() {
                            let _ = send_anthropic_event(
                                &tx,
                                "content_block_stop",
                                &json!({"type": "content_block_stop", "index": idx}),
                            )
                            .await;
                        }
                        let idx = next_idx;
                        next_idx += 1;
                        cur_block_idx = Some(idx);
                        cur_block_kind = "tool_use";
                        let tid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_1");
                        let _ = send_anthropic_event(
                            &tx,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tid,
                                    "name": fname,
                                    "input": {}
                                }
                            }),
                        )
                        .await;
                    }
                    if let Some(fargs) = tc
                        .pointer("/function/arguments")
                        .and_then(|v| v.as_str())
                    {
                        if !fargs.is_empty() {
                            if let Some(idx) = cur_block_idx {
                                let _ = send_anthropic_event(
                                    &tx,
                                    "content_block_delta",
                                    &json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": fargs
                                        }
                                    }),
                                )
                                .await;
                            }
                        }
                    }
                }
            }
        }

        if cur_block_idx.is_none() && next_idx == 0 {
            let _ = send_anthropic_event(
                &tx,
                "content_block_start",
                &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            )
            .await;
            cur_block_idx = Some(0);
        }
        if let Some(idx) = cur_block_idx.take() {
            let _ = send_anthropic_event(
                &tx,
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": idx}),
            )
            .await;
        }

        let stop_reason = if saw_tool_call { "tool_use" } else { "end_turn" };
        let _ = send_anthropic_event(
            &tx,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                "usage": {"output_tokens": out_tokens}
            }),
        )
        .await;
        let _ = send_anthropic_event(&tx, "message_stop", &json!({"type": "message_stop"})).await;
        mark_ready(&engine).await;
    });

    let body = Body::from_stream(ReceiverStream::new(rx));
    let mut resp = Response::new(body);
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        "text/event-stream; charset=utf-8".parse().unwrap(),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    with_cors(resp)
}

async fn send_anthropic_event(
    tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ev_name: &str,
    data: &Value,
) -> Result<(), ()> {
    let s = format!("event: {ev_name}\ndata: {}\n\n", data);
    tx.send(Ok(Bytes::from(s))).await.map_err(|_| ())
}

// ============================================================================
// Ollama Compatible API (/api/version, /api/tags, /api/ps, /api/chat, /api/generate)
// ============================================================================

async fn ollama_version() -> Response {
    with_cors(Json(json!({ "version": "0.6.0-llmtuner-znver3" })).into_response())
}

async fn ollama_tags(State(st): State<Arc<AppState>>) -> Response {
    let models = st
        .engine
        .discover_models()
        .into_iter()
        .filter(|m| m.ready)
        .map(|m| {
            json!({
                "name": m.id,
                "model": m.id,
                "modified_at": "2026-12-10T00:00:00Z",
                "size": (m.size_gib * 1073741824.0) as u64,
                "digest": "llmtuner-znver3",
                "details": {
                    "format": "gguf",
                    "family": "qwen",
                    "parameter_size": m.active_params,
                    "quantization_level": "Dynamic"
                }
            })
        })
        .collect::<Vec<_>>();
    with_cors(Json(json!({ "models": models })).into_response())
}

async fn ollama_ps(State(st): State<Arc<AppState>>) -> Response {
    let t = st.engine.telemetry.read().await.clone();
    with_cors(
        Json(json!({
            "models": [{
                "name": t.active_model_id,
                "model": t.active_model_id,
                "size": 0,
                "digest": "llmtuner-znver3"
            }]
        }))
        .into_response(),
    )
}

async fn ollama_chat(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": e}))).into_response(),
        );
    }
    let active_id = st.engine.config.read().await.model_id.clone();
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let msgs = req.get("messages").cloned().unwrap_or_else(|| json!([]));
    let oai_body = json!({
        "model": active_id,
        "messages": msgs,
        "stream": is_stream,
        "timings_per_token": true,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"},
    });
    ollama_dispatch(st, oai_body, is_stream, true).await
}

async fn ollama_generate(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if let Err(e) = st.engine.wait_until_ready(60).await {
        return with_cors(
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": e}))).into_response(),
        );
    }
    let active_id = st.engine.config.read().await.model_id.clone();
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let mut msgs = Vec::new();
    if let Some(sys) = req.get("system").and_then(|v| v.as_str()) {
        if !sys.is_empty() {
            msgs.push(json!({"role": "system", "content": sys}));
        }
    }
    msgs.push(json!({"role": "user", "content": prompt}));
    let oai_body = json!({
        "model": active_id,
        "messages": msgs,
        "stream": is_stream,
        "timings_per_token": true,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"},
    });
    ollama_dispatch(st, oai_body, is_stream, false).await
}

async fn ollama_dispatch(
    st: Arc<AppState>,
    oai_body: Value,
    is_stream: bool,
    is_chat: bool,
) -> Response {
    let model_name = st.engine.config.read().await.model_id.clone();
    if !is_stream {
        match backend_post_json(&st.engine, "/v1/chat/completions", &oai_body).await {
            Ok((_, val)) => {
                let txt = val
                    .pointer("/choices/0/message/content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let out = if is_chat {
                    json!({
                        "model": model_name,
                        "done": true,
                        "message": {"role": "assistant", "content": txt}
                    })
                } else {
                    json!({
                        "model": model_name,
                        "done": true,
                        "response": txt
                    })
                };
                with_cors(Json(out).into_response())
            }
            Err(e) => with_cors(
                (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response(),
            ),
        }
    } else {
        let engine = Arc::clone(&st.engine);
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        tokio::spawn(async move {
            mark_reading(&engine).await;
            if let Ok(mut lines_rx) =
                open_backend_sse_lines(Arc::clone(&engine), "/v1/chat/completions", &oai_body).await
            {
                let mut first = true;
                while let Some(line) = lines_rx.recv().await {
                    let trimmed = line.trim();
                    if !trimmed.starts_with("data:") {
                        continue;
                    }
                    let payload = trimmed.trim_start_matches("data:").trim();
                    if payload == "[DONE]" {
                        break;
                    }
                    if let Ok(val) = serde_json::from_str::<Value>(payload) {
                        engine.update_timings_from_json(&val).await;
                        if let Some(txt) = val
                            .pointer("/choices/0/delta/content")
                            .and_then(|v| v.as_str())
                        {
                            if !txt.is_empty() {
                                if first {
                                    first = false;
                                    mark_writing(&engine).await;
                                }
                                let chunk = if is_chat {
                                    json!({"model": model_name, "done": false, "message": {"role": "assistant", "content": txt}})
                                } else {
                                    json!({"model": model_name, "done": false, "response": txt})
                                };
                                let _ = tx.send(Ok(Bytes::from(format!("{chunk}\n")))).await;
                            }
                        }
                    }
                }
            }
            let final_chunk = if is_chat {
                json!({"model": model_name, "done": true, "message": {"role": "assistant", "content": ""}})
            } else {
                json!({"model": model_name, "done": true, "response": ""})
            };
            let _ = tx.send(Ok(Bytes::from(format!("{final_chunk}\n")))).await;
            mark_ready(&engine).await;
        });

        let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            "application/x-ndjson".parse().unwrap(),
        );
        with_cors(resp)
    }
}

// ============================================================================
// Low-Latency Zero-TLS Loopback HTTP/1.1 Transport + Real-Time Telemetry Tap
// ============================================================================

async fn mark_reading(engine: &EngineManager) {
    let mut t = engine.telemetry.write().await;
    t.state = "READING".to_string();
    t.total_requests += 1;
}

async fn mark_writing(engine: &EngineManager) {
    let mut t = engine.telemetry.write().await;
    t.state = "WRITING".to_string();
}

async fn mark_ready(engine: &EngineManager) {
    let mut t = engine.telemetry.write().await;
    if t.state == "READING" || t.state == "WRITING" {
        t.state = "READY".to_string();
    }
}

async fn open_backend_http(
    port: u16,
    path: &str,
    body_bytes: &[u8],
) -> Result<(u16, bool, Option<usize>, BufReader<TcpStream>), String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .map_err(|e| format!("Backend connect error: {e}"))?;
    let _ = stream.set_nodelay(true);

    let header_block = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream
        .write_all(header_block.as_bytes())
        .await
        .map_err(|e| format!("Backend header write error: {e}"))?;
    stream
        .write_all(body_bytes)
        .await
        .map_err(|e| format!("Backend body write error: {e}"))?;

    let mut reader = BufReader::with_capacity(65536, stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| format!("Backend status read error: {e}"))?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);

    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    loop {
        let mut hline = String::new();
        let n = reader
            .read_line(&mut hline)
            .await
            .map_err(|e| format!("Backend header read error: {e}"))?;
        if n == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
        let lower = hline.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        } else if lower.starts_with("content-length:") {
            if let Some(v) = lower.split(':').nth(1) {
                content_len = v.trim().parse::<usize>().ok();
            }
        }
    }

    Ok((status_code, chunked, content_len, reader))
}

async fn read_full_http_body(
    chunked: bool,
    content_len: Option<usize>,
    mut reader: BufReader<TcpStream>,
) -> Result<Vec<u8>, String> {
    if chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            let n = reader
                .read_line(&mut sz_line)
                .await
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let chunk_sz = usize::from_str_radix(hex, 16).unwrap_or(0);
            if chunk_sz == 0 {
                break;
            }
            let start = out.len();
            out.resize(start + chunk_sz, 0);
            reader
                .read_exact(&mut out[start..])
                .await
                .map_err(|e| e.to_string())?;
            let mut crlf = [0_u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
        }
        Ok(out)
    } else if let Some(len) = content_len {
        let mut out = vec![0_u8; len];
        reader.read_exact(&mut out).await.map_err(|e| e.to_string())?;
        Ok(out)
    } else {
        let mut out = Vec::new();
        reader.read_to_end(&mut out).await.map_err(|e| e.to_string())?;
        Ok(out)
    }
}

async fn backend_post_json(
    engine: &EngineManager,
    path: &str,
    body: &Value,
) -> Result<(StatusCode, Value), String> {
    mark_reading(engine).await;
    let payload = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let res = open_backend_http(engine.backend_port, path, &payload).await;
    let (code, chunked, clen, reader) = match res {
        Ok(t) => t,
        Err(e) => {
            mark_ready(engine).await;
            return Err(e);
        }
    };
    mark_writing(engine).await;
    let raw = match read_full_http_body(chunked, clen, reader).await {
        Ok(b) => b,
        Err(e) => {
            mark_ready(engine).await;
            return Err(e);
        }
    };
    let parsed: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&raw)}));
    engine.update_timings_from_json(&parsed).await;
    mark_ready(engine).await;
    let st = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    Ok((st, parsed))
}

async fn open_backend_sse_lines(
    engine: Arc<EngineManager>,
    path: &str,
    body: &Value,
) -> Result<tokio::sync::mpsc::Receiver<String>, String> {
    let payload = serde_json::to_vec(body).map_err(|e| e.to_string())?;
    let (code, chunked, clen, mut reader) =
        open_backend_http(engine.backend_port, path, &payload).await?;

    if code >= 400 {
        let err_bytes = read_full_http_body(chunked, clen, reader)
            .await
            .unwrap_or_default();
        let err_txt = String::from_utf8_lossy(&err_bytes).to_string();
        return Err(format!("Backend HTTP {code}: {err_txt}"));
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<String>(128);
    tokio::spawn(async move {
        let mut line_buf = Vec::<u8>::with_capacity(4096);
        if chunked {
            loop {
                let mut sz_line = String::new();
                if reader.read_line(&mut sz_line).await.unwrap_or(0) == 0 {
                    break;
                }
                let hex = sz_line.trim().split(';').next().unwrap_or("0");
                let Ok(chunk_sz) = usize::from_str_radix(hex, 16) else {
                    break;
                };
                if chunk_sz == 0 {
                    break;
                }
                let mut chunk = vec![0_u8; chunk_sz];
                if reader.read_exact(&mut chunk).await.is_err() {
                    break;
                }
                // Consume the chunk's trailing CRLF (or LF) safely without over-reading
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer).await;

                for &b in &chunk {
                    if b == b'\n' {
                        let s = String::from_utf8_lossy(&line_buf).trim_end_matches('\r').to_string();
                        line_buf.clear();
                        if tx.send(s).await.is_err() {
                            return;
                        }
                    } else {
                        line_buf.push(b);
                    }
                }
            }
        } else {
            loop {
                let mut s = String::new();
                match reader.read_line(&mut s).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx
                            .send(s.trim_end_matches(&['\r', '\n'][..]).to_string())
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
            }
        }
        if !line_buf.is_empty() {
            let s = String::from_utf8_lossy(&line_buf).to_string();
            let _ = tx.send(s).await;
        }
    });

    Ok(rx)
}

async fn proxy_sse_with_telemetry(
    engine: Arc<EngineManager>,
    path: &str,
    body: &Value,
) -> Response {
    mark_reading(&engine).await;
    let mut lines_rx = match open_backend_sse_lines(Arc::clone(&engine), path, body).await {
        Ok(r) => r,
        Err(e) => {
            mark_ready(&engine).await;
            return with_cors(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": {"message": e}})),
                )
                    .into_response(),
            );
        }
    };

    let active_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_string();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(128);
    tokio::spawn(async move {
        let mut first_delta = true;
        let t_req = std::time::Instant::now();
        let mut live_toks: u64 = 0;
        let mut t_first_tok: Option<std::time::Instant> = None;
        let mut saw_finish_reason = false;
        let mut saw_done = false;
        let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(5));
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        keepalive.tick().await; // consume immediate first tick

        loop {
            let line = tokio::select! {
                _ = keepalive.tick() => {
                    // SSE comment keeps HTTP clients (OpenCode/Bun/undici) alive during long prompt prefill
                    if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        break;
                    }
                    continue;
                }
                maybe_line = lines_rx.recv() => {
                    match maybe_line {
                        Some(l) => l,
                        None => break,
                    }
                }
            };

            let trimmed = line.trim();
            if trimmed.starts_with("data:") {
                let data_str = trimmed.trim_start_matches("data:").trim();
                if data_str == "[DONE]" {
                    saw_done = true;
                } else if let Ok(val) = serde_json::from_str::<Value>(data_str) {
                    engine.update_timings_from_json(&val).await;
                    if val
                        .pointer("/choices/0/finish_reason")
                        .and_then(|v| v.as_str())
                        .map(|s| !s.is_empty())
                        .unwrap_or(false)
                    {
                        saw_finish_reason = true;
                    }
                    let has_tok = val
                        .pointer("/choices/0/delta/content")
                        .and_then(|v| v.as_str())
                        .map(|s| !s.is_empty())
                        .unwrap_or(false)
                        || val
                            .pointer("/choices/0/delta/reasoning_content")
                            .and_then(|v| v.as_str())
                            .map(|s| !s.is_empty())
                            .unwrap_or(false)
                        || val
                            .pointer("/choices/0/delta/tool_calls")
                            .and_then(|v| v.as_array())
                            .map(|a| !a.is_empty())
                            .unwrap_or(false);

                    if has_tok {
                        live_toks += 1;
                        if first_delta {
                            first_delta = false;
                            let ttft = t_req.elapsed().as_secs_f64();
                            t_first_tok = Some(std::time::Instant::now());
                            let mut t = engine.telemetry.write().await;
                            t.state = "WRITING".to_string();
                            if t.read_seconds == 0.0 {
                                t.read_seconds = (ttft * 100.0).round() / 100.0;
                            }
                        } else if let Some(t0) = t_first_tok {
                            let dt = t0.elapsed().as_secs_f64();
                            if dt > 0.08 && val.get("timings").is_none() {
                                let mut t = engine.telemetry.write().await;
                                t.write_tokens = live_toks;
                                t.write_seconds = (dt * 100.0).round() / 100.0;
                                t.write_tok_per_sec =
                                    (((live_toks as f64) / dt) * 10.0).round() / 10.0;
                            }
                        }
                    }
                }
            }
            if trimmed == "data: [DONE]" && !saw_finish_reason {
                // Guarantee a finish_reason chunk before [DONE] so OpenAI SDKs (e.g. OpenCode) never reject the stream
                let fallback_chunk = json!({
                    "id": "chatcmpl-llmtuner-finish",
                    "object": "chat.completion.chunk",
                    "created": 1765000000,
                    "model": active_model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                });
                let _ = tx
                    .send(Ok(Bytes::from(format!("data: {fallback_chunk}\n\n"))))
                    .await;
                saw_finish_reason = true;
            }
            let out_line = format!("{line}\n");
            if tx.send(Ok(Bytes::from(out_line))).await.is_err() {
                break;
            }
        }

        if !saw_finish_reason {
            let fallback_chunk = json!({
                "id": "chatcmpl-llmtuner-finish",
                "object": "chat.completion.chunk",
                "created": 1765000000,
                "model": active_model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            });
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {fallback_chunk}\n\n"))))
                .await;
        }
        if !saw_done {
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
        }
        mark_ready(&engine).await;
    });

    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        "text/event-stream; charset=utf-8".parse().unwrap(),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    with_cors(resp)
}
