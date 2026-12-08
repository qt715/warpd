//! Zero-overhead `tokio` + `axum` OpenAI-compatible HTTP/SSE server (port of `warp_engine/server.py`):
//! `/health`, `/v1/models`, `/v1/chat/completions` (non-streaming + SSE), `/preferences`.

pub mod prompt;

use crate::openai::{
    Delta, MODEL_ALIASES, ThinkAndToolStreamParser, extract_multimodal_messages, format_timings, parse_qwen_tool_calls, resolve_loop_depth,
    split_think_and_content,
};
use crate::prefs::PreferenceDb;
use crate::pyjson::{dumps, py_str};
use crate::sampling::{EnvSource, ProcessEnv, SamplingOverrides, SamplingParams, SpecialTokenIds, ToolGrammarRegistry};
use crate::scheduler::batcher::{BatcherHandle, GenEvent, GenRequest, GenResult};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use prompt::{PromptContext, TokPrefixCache, prepare_prompt};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub struct ServerConfig {
    pub model_name: String,
    pub max_ctx: usize,
    pub default_loops: usize,
    pub max_batch: usize,
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub batcher: BatcherHandle,
    pub tokenizer: Arc<tokenizers::Tokenizer>,
    pub registry: Option<Arc<ToolGrammarRegistry>>,
    pub specials: SpecialTokenIds,
    pub stop_ids: HashSet<u32>,
    pub prefs: Option<PreferenceDb>,
    pub prefix_cache: TokPrefixCache,
    pub default_latent_thinking: bool,
    pub latent_available: bool,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn detail(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, axum::Json(json!({"detail": msg.into()}))).into_response()
}

fn random_hex(n: usize) -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    (0..n).map(|_| char::from_digit(rng.random_range(0..16), 16).unwrap()).collect()
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/preferences", get(get_preferences).post(add_preference))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(tower_http::cors::CorsLayer::very_permissive())
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let info = &st.batcher.info;
    let env = ProcessEnv;
    let envs = |k: &str, d: &str| env.get(k).unwrap_or_else(|| d.to_string());
    let envf = |k: &str, d: f64| env.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
    let gib = (1u64 << 30) as f64;
    let swarm = st.batcher.stats().await;
    let body = json!({
        "status": "ok",
        "model": st.cfg.model_name,
        "engine": "warpd-native-rust-cuda",
        "precision": "w4a16",
        "kv_dtype": "q4",
        "max_ctx": st.cfg.max_ctx,
        "default_loops": st.cfg.default_loops,
        "max_loops": info.max_loops,
        "swarm_batcher": swarm,
        "mmflash": false,
        "vision_enabled": false,
        "audio_enabled": false,
        "ncm_enabled": info.ncm_scales > 0,
        "ncm_scales": info.ncm_scales,
        "wsp_active": info.wsp_active,
        "overrefusal_layers": info.overrefusal_layers,
        "qsa_enabled": info.qsa_enabled,
        "qsa_top_k_blocks": if info.qsa_enabled { info.qsa_top_k_blocks } else { 0 },
        "qsa_min_ctx": if info.qsa_enabled { info.qsa_min_ctx } else { 0 },
        "qsa_block_size": info.qsa_block_size,
        "strict_tools_llguidance": st.registry.is_some(),
        "strict_tools_xgrammar": st.registry.is_some(),
        "sampler_defaults": {
            "top_k": envf("WARP_DEFAULT_TOP_K", 20.0) as i64,
            "min_p": envf("WARP_DEFAULT_MIN_P", 0.0),
            "top_n_sigma": envf("WARP_DEFAULT_TOP_N_SIGMA", -1.0),
            "dry_multiplier": envf("WARP_DEFAULT_DRY_MULTIPLIER", 0.8),
            "dry_base": envf("WARP_DEFAULT_DRY_BASE", 1.75),
            "dry_allowed_length": envf("WARP_DEFAULT_DRY_ALLOWED_LEN", 2.0) as i64,
            "dry_penalty_last_n": envf("WARP_DEFAULT_DRY_LAST_N", 1024.0) as i64,
            "rep_penalty": envf("WARP_DEFAULT_REP_PENALTY", 1.0),
            "presence_penalty": envf("WARP_DEFAULT_PRESENCE_PENALTY", 0.15),
            "code_temperature": envs("WARP_DEFAULT_CODE_TEMP", "0.35"),
            "thinking_budget": envf("WARP_DEFAULT_THINKING_BUDGET", 0.0) as i64,
            "strict_tools": envs("WARP_STRICT_TOOLS", "1"),
        },
        "jump_forward_tokens": swarm.get("total_grammar_jump_tokens").cloned().unwrap_or(json!(0)),
        "dry_penalized_steps": swarm.get("total_dry_penalized_steps").cloned().unwrap_or(json!(0)),
        "latent_thinking_default": st.default_latent_thinking,
        "continual_learning": false,
        "quic_port": Value::Null,
        "quic_alpn": [],
        "gpu": {
            "index": info.device_index,
            "pci_bus_id": info.pci_bus_id,
            "sm_count": info.sm_count,
            "flash_decode_splits": info.num_splits,
        },
        "vram_allocated_gib": swarm.get("vram_used_gib").cloned().unwrap_or(json!(info.vram_used_gib)),
        "vram_total_gib": (info.vram_total_gib * 100.0).round() / 100.0,
        "weights_gib": ((info.weights_bytes as f64 / gib) * 100.0).round() / 100.0,
        "kv_pool_gib": ((info.kv_bytes as f64 / gib) * 100.0).round() / 100.0,
        "load_time_s": (info.load_time_s * 100.0).round() / 100.0,
    });
    axum::Json(body).into_response()
}

async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    let now = now_unix();
    let mut ids: Vec<String> = MODEL_ALIASES.iter().map(|m| m.id.to_string()).collect();
    if !ids.contains(&st.cfg.model_name) {
        ids.insert(0, st.cfg.model_name.clone());
    }
    let data: Vec<Value> =
        ids.iter().map(|id| json!({"id": id, "object": "model", "created": now, "owned_by": "warp-engine-run7"})).collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

async fn get_preferences(State(st): State<Arc<AppState>>) -> Response {
    let prefs = st.prefs.as_ref().map(|p| p.list_all().unwrap_or_default()).unwrap_or_default();
    axum::Json(json!({"preferences": prefs})).into_response()
}

async fn add_preference(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<Value>(&body) else { return detail(StatusCode::UNPROCESSABLE_ENTITY, "invalid JSON body") };
    let Some(prefs) = st.prefs.as_ref() else { return detail(StatusCode::BAD_REQUEST, "preferences db not configured (--prefs-db)") };
    let g = |k: &str, d: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or(d).to_string();
    let Some(pattern) = v.get("pattern").and_then(|x| x.as_str()) else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "field required: pattern");
    };
    match prefs.add_preference(&g("category", "workflow"), pattern, &g("policy", "allow"), &g("note", "")) {
        Ok(id) => axum::Json(json!({"id": id, "ok": true})).into_response(),
        Err(e) => detail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

/// Parsed + validated `ChatCompletionRequest` (pydantic constraints of `warp_engine/server.py`).
struct ChatReq {
    model: String,
    messages: Vec<Value>,
    max_tokens: usize,
    overrides: SamplingOverrides,
    stream: bool,
    tools: Option<Vec<Value>>,
    reasoning_effort: Option<String>,
    num_loops: Option<i64>,
    chat_template_kwargs: Option<Map<String, Value>>,
}

fn parse_chat_request(v: &Value) -> Result<ChatReq, String> {
    let obj = v.as_object().ok_or("request body must be a JSON object")?;
    let num = |k: &str, lo: f64, hi: f64, lo_incl: bool| -> Result<Option<f64>, String> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => {
                let x = n.as_f64().unwrap_or(f64::NAN);
                let ok_lo = if lo_incl { x >= lo } else { x > lo };
                if !(ok_lo && x <= hi) {
                    return Err(format!("{k}: value {x} out of range [{lo}, {hi}]"));
                }
                Ok(Some(x))
            }
            Some(Value::String(s)) => s.trim().parse::<f64>().map(Some).map_err(|_| format!("{k}: not a number")),
            _ => Err(format!("{k}: not a number")),
        }
    };
    let int = |k: &str, lo: f64, hi: f64| -> Result<Option<i64>, String> {
        let x = num(k, lo, hi, true)?;
        match x {
            Some(f) if f.fract() != 0.0 => Err(format!("{k}: must be an integer")),
            other => Ok(other.map(|f| f as i64)),
        }
    };
    let boolean = |k: &str| -> Result<Option<bool>, String> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            _ => Err(format!("{k}: not a boolean")),
        }
    };
    let messages: Vec<Value> = match obj.get("messages") {
        Some(Value::Array(a)) => a
            .iter()
            .map(|m| {
                let mo = m.as_object().ok_or("messages[]: must be objects")?;
                let role = mo.get("role").and_then(|r| r.as_str()).ok_or("messages[].role: field required")?;
                // pydantic ChatMessage keeps only these fields (`model_dump(exclude_none=True)`).
                let mut out = Map::new();
                out.insert("role".into(), Value::String(role.into()));
                out.insert("content".into(), mo.get("content").cloned().unwrap_or(Value::String(String::new())));
                for k in ["tool_calls", "tool_call_id", "name"] {
                    if let Some(x) = mo.get(k).filter(|x| !x.is_null()) {
                        out.insert(k.into(), x.clone());
                    }
                }
                if out.get("content").is_some_and(|c| c.is_null()) {
                    out.remove("content");
                }
                Ok(Value::Object(out))
            })
            .collect::<Result<_, &str>>()
            .map_err(|e| e.to_string())?,
        _ => return Err("messages: field required".into()),
    };
    let max_tokens = int("max_tokens", 1.0, 131072.0)?.unwrap_or(16384);
    let max_completion = int("max_completion_tokens", 1.0, 131072.0)?;
    let f32o = |x: Option<f64>| x.map(|v| v as f32);
    let overrides = SamplingOverrides {
        temperature: f32o(num("temperature", 0.0, 2.0, true)?),
        code_temperature: f32o(num("code_temperature", 0.0, 2.0, true)?),
        top_p: f32o(num("top_p", 0.0, 1.0, false)?),
        top_k: int("top_k", 0.0, 250000.0)?,
        min_p: f32o(num("min_p", 0.0, 1.0, true)?),
        top_n_sigma: f32o(num("top_n_sigma", -1.0, 20.0, true)?),
        adaptive_target: f32o(num("adaptive_target", -1.0, 1.0, true)?),
        adaptive_decay: f32o(num("adaptive_decay", 0.0, 0.999, true)?),
        presence_penalty: f32o(num("presence_penalty", -2.0, 2.0, true)?),
        frequency_penalty: f32o(num("frequency_penalty", -2.0, 2.0, true)?),
        repetition_penalty: f32o(num("repetition_penalty", 0.5, 2.0, true)?),
        dry_multiplier: f32o(num("dry_multiplier", 0.0, 5.0, true)?),
        dry_base: f32o(num("dry_base", 1.0, 4.0, true)?),
        dry_allowed_length: int("dry_allowed_length", 1.0, 16.0)?.map(|x| x as usize),
        dry_penalty_last_n: int("dry_penalty_last_n", 0.0, 8192.0)?.map(|x| x as usize),
        thinking_budget: int("thinking_budget", 0.0, 65536.0)?.map(|x| x as usize),
        strict_tools: boolean("strict_tools")?,
        has_tools: false,
    };
    let tools = match obj.get("tools") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) => Some(a.clone()),
        _ => return Err("tools: must be a list".into()),
    };
    let chat_template_kwargs = match obj.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(Value::Object(o)) => Some(o.clone()),
        _ => return Err("chat_template_kwargs: must be an object".into()),
    };
    Ok(ChatReq {
        model: obj.get("model").and_then(|m| m.as_str()).unwrap_or("qwen35-4b-loop-run7").to_string(),
        messages,
        max_tokens: max_completion.unwrap_or(max_tokens) as usize,
        overrides,
        stream: boolean("stream")?.unwrap_or(false),
        tools,
        reasoning_effort: obj.get("reasoning_effort").filter(|v| !v.is_null()).map(py_str),
        num_loops: int("num_loops", 1.0, 5.0)?,
        chat_template_kwargs,
    })
}

fn inject_preferences(prefs: &PreferenceDb, msgs: &mut [Value]) {
    let Some(last) = msgs.last_mut() else { return };
    if last.get("role").and_then(|r| r.as_str()) != Some("user") {
        return;
    }
    let content = last.get("content").cloned().unwrap_or(Value::String(String::new()));
    let probe = match &content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some("text"))
            .map(|p| p.get("text").map(py_str).unwrap_or_default())
            .collect::<Vec<_>>()
            .join(" "),
        _ => return,
    };
    let Ok(matched) = prefs.match_preferences(&probe) else { return };
    if matched.is_empty() {
        return;
    }
    let block = format!(
        "Remembered user preferences:\n{}",
        matched.iter().map(|p| format!("- [{}] {}: {}", p.policy, p.pattern, p.note)).collect::<Vec<_>>().join("\n")
    );
    let new_content = match content {
        Value::String(s) => Value::String(format!("{block}\n\n{s}")),
        Value::Array(parts) => {
            let mut v = vec![json!({"type": "text", "text": block})];
            v.extend(parts);
            Value::Array(v)
        }
        other => other,
    };
    if let Some(o) = last.as_object_mut() {
        o.insert("content".into(), new_content);
    }
}

struct Prepared {
    ids: Vec<u32>,
    starts_in_think: bool,
}

/// Disconnect guard: flags the in-flight generation as cancelled when the SSE body is dropped.
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn usage_json(res: &GenResult) -> Value {
    json!({
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_tokens": res.prompt_tokens + res.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
    })
}

fn timings_json(res: &GenResult) -> Value {
    format_timings(res.prompt_tokens, res.completion_tokens, res.ttft_s * 1000.0, res.decode_tok_s, res.prefill_tok_s, res.cached_tokens)
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn clamp_max_new_tokens(requested: usize, max_ctx: usize, prompt_len: usize) -> usize {
    let avail_new = max_ctx.saturating_sub(prompt_len).max(1);
    requested.min(avail_new).min(131072).max(1)
}

fn finish_reason(hit_max_tokens: bool, has_tool_calls: bool) -> &'static str {
    if hit_max_tokens {
        "length"
    } else if has_tool_calls {
        "tool_calls"
    } else {
        "stop"
    }
}
async fn chat_completions(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid JSON: {e}")),
    };
    let req = match parse_chat_request(&raw) {
        Ok(r) => r,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let extracted = extract_multimodal_messages(&req.messages);
    let mut norm_msgs = extracted.messages;
    if let Some(p) = st.prefs.as_ref() {
        inject_preferences(p, &mut norm_msgs);
    }
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let mut ov = req.overrides.clone();
    ov.has_tools = has_tools;
    let sp = SamplingParams::from_env_defaults(&ov, &ProcessEnv);
    let n_loops = resolve_loop_depth(&req.model, req.reasoning_effort.as_deref(), req.num_loops, st.cfg.default_loops);
    let req_id = format!("chatcmpl-{}", random_hex(12));
    let created = now_unix();

    // CPU-heavy work (template, tokenisation, grammar compile) off the async reactor.
    let st2 = st.clone();
    let tools = req.tools.clone();
    let ctk = req.chat_template_kwargs.clone();
    let strict = sp.strict_tools;
    let prep = tokio::task::spawn_blocking(move || -> anyhow::Result<(Prepared, Option<crate::sampling::ToolCallMatcher>)> {
        let ctx = PromptContext {
            tokenizer: &st2.tokenizer,
            default_latent_thinking: st2.default_latent_thinking,
            latent_available: st2.latent_available,
            prefix_cache: &st2.prefix_cache,
        };
        let p = prepare_prompt(&ctx, &norm_msgs, tools.as_deref(), ctk.as_ref())?;
        let matcher = match (strict, tools.as_deref(), st2.registry.as_ref()) {
            (true, Some(t), Some(reg)) if !t.is_empty() => reg.get_matcher(t)?,
            _ => None,
        };
        Ok((Prepared { ids: p.ids, starts_in_think: p.starts_in_think }, matcher))
    })
    .await;
    let (prep, matcher) = match prep {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(e) => return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")),
    };
    if prep.ids.len() + 16 >= st.cfg.max_ctx {
        let msg = format!("Prompt length {} exceeds max_ctx {}", prep.ids.len(), st.cfg.max_ctx);
        if !req.stream {
            return detail(StatusCode::BAD_REQUEST, msg);
        }
        let err = format!("data: {}\n\ndata: [DONE]\n\n", dumps(&json!({"error": {"message": format!("ValueError('{msg}')")}}), true));
        return sse_response(Body::from(err));
    }

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let max_new_tokens = clamp_max_new_tokens(req.max_tokens, st.cfg.max_ctx, prep.ids.len());
    let gen_req = GenRequest {
        prompt_ids: prep.ids,
        starts_in_think: prep.starts_in_think,
        num_loops: n_loops,
        max_new_tokens,
        params: sp,
        tool_matcher: matcher,
        events: tx,
        cancel: cancel.clone(),
        capture_topk: 0,
        captured: None,
    };
    if let Err(e) = st.batcher.submit(gen_req) {
        return detail(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}"));
    }

    if !req.stream {
        let _guard = CancelOnDrop(cancel);
        let res = loop {
            match rx.recv().await {
                Some(GenEvent::Token(_)) => continue,
                Some(GenEvent::Done(r)) => break r,
                Some(GenEvent::Error(e)) => return detail(StatusCode::INTERNAL_SERVER_ERROR, e),
                None => return detail(StatusCode::INTERNAL_SERVER_ERROR, "generation aborted"),
            }
        };
        let raw_txt = if prep.starts_in_think && res.text.contains("</think>") && !res.text.starts_with("<think>") {
            format!("<think>{}", res.text)
        } else {
            res.text.clone()
        };
        let (rc, content) = split_think_and_content(&raw_txt);
        let (content, tcs) = parse_qwen_tool_calls(&content);
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(content));
        if !rc.is_empty() {
            msg.insert("reasoning_content".into(), json!(rc));
        }
        if !tcs.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(tcs.iter().map(|t| t.to_json()).collect()));
        }
        let body = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish_reason(res.hit_max_tokens, !tcs.is_empty())}],
            "usage": usage_json(&res),
            "timings": timings_json(&res),
            "warp_metrics": {
                "loops_executed": res.loops_executed,
                "active_concepts": [],
                "latent_thoughts_run": 0,
                "thinking_route": res.thinking_route,
                "think_tokens_used": res.think_tokens_used,
                "think_budget_hit": res.think_budget_hit,
                "prob_uncertainty": 0.0,
                "prob_logit_uncertainty": 0.0,
                "prob_entropy": 0.0,
                "final_loop_mixture_active": false,
                "mopd_enabled": false,
                "ttft_ms": r2(res.ttft_s * 1000.0),
                "decode_tok_s": r2(res.decode_tok_s),
                "prefill_tok_s": r2(res.prefill_tok_s),
                "mean_accepted": 1.0,
                "cached_tokens": res.cached_tokens,
                "new_prompt_tokens": res.new_prompt_tokens,
                "vision_encoded": false,
                "grammar_jump_tokens": res.grammar_jump_tokens,
                "dry_penalized_steps": res.dry_penalized_steps,
            },
        });
        return axum::Json(body).into_response();
    }

    // Streaming SSE.
    let tokenizer = st.tokenizer.clone();
    let stop_ids = st.stop_ids.clone();
    let model = req.model.clone();
    let starts_in_think = prep.starts_in_think;
    let (out_tx, out_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(256);
    tokio::spawn(async move {
        let _guard = CancelOnDrop(cancel);
        let mut parser = ThinkAndToolStreamParser::new(starts_in_think);
        let mut decoder = IncrementalDecoder::default();
        let mut sent_role = false;
        let mut last_emit = Instant::now();
        let chunk = |d: Map<String, Value>, finish: Value| -> String {
            let c = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": Value::Object(d), "finish_reason": finish}],
            });
            format!("data: {}\n\n", dumps(&c, true))
        };
        let emit = |deltas: Vec<Delta>, sent_role: &mut bool| -> String {
            let mut s = String::new();
            for d in deltas {
                let mut m = d.to_json();
                if !*sent_role {
                    let mut with_role = Map::new();
                    with_role.insert("role".into(), json!("assistant"));
                    with_role.extend(m);
                    m = with_role;
                    *sent_role = true;
                }
                s.push_str(&chunk(m, Value::Null));
            }
            s
        };
        loop {
            let ev = match tokio::time::timeout(Duration::from_secs(1), rx.recv()).await {
                Err(_) => {
                    if out_tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        return;
                    }
                    last_emit = Instant::now();
                    continue;
                }
                Ok(None) => return,
                Ok(Some(ev)) => ev,
            };
            match ev {
                GenEvent::Token(tid) => {
                    if stop_ids.contains(&tid) {
                        continue;
                    }
                    let piece = decoder.push(&tokenizer, tid);
                    let s = emit(parser.feed(&piece), &mut sent_role);
                    if !s.is_empty() {
                        last_emit = Instant::now();
                        if out_tx.send(Ok(Bytes::from(s))).await.is_err() {
                            return;
                        }
                    } else if last_emit.elapsed() >= Duration::from_secs(1) {
                        last_emit = Instant::now();
                        if out_tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                            return;
                        }
                    }
                }
                GenEvent::Done(res) => {
                    let mut s = emit(parser.feed(&decoder.finish(&tokenizer)), &mut sent_role);
                    s.push_str(&emit(parser.flush(), &mut sent_role));
                    let end = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason(res.hit_max_tokens, !parser.emitted_tool_calls.is_empty())}],
                        "usage": usage_json(&res),
                        "timings": timings_json(&res),
                        "warp_metrics": {
                            "loops_executed": res.loops_executed,
                            "ttft_ms": r2(res.ttft_s * 1000.0),
                            "decode_tok_s": r2(res.decode_tok_s),
                            "mean_accepted": 1.0,
                            "cached_tokens": res.cached_tokens,
                            "new_prompt_tokens": res.new_prompt_tokens,
                        },
                    });
                    s.push_str(&format!("data: {}\n\ndata: [DONE]\n\n", dumps(&end, true)));
                    let _ = out_tx.send(Ok(Bytes::from(s))).await;
                    return;
                }
                GenEvent::Error(e) => {
                    let s = format!("data: {}\n\ndata: [DONE]\n\n", dumps(&json!({"error": {"message": e}}), true));
                    let _ = out_tx.send(Ok(Bytes::from(s))).await;
                    return;
                }
            }
        }
    });
    sse_response(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(out_rx)))
}

fn sse_response(body: Body) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(body)
        .unwrap()
}

/// Streaming detokenizer: emits text as soon as it is valid UTF-8 (per-token pieces are identical
/// to `tokenizer.decode([tid])` except that byte-fallback fragments of multi-byte characters are
/// held back until complete instead of being emitted as U+FFFD).
#[derive(Default)]
pub struct IncrementalDecoder {
    pending: Vec<u32>,
}

impl IncrementalDecoder {
    pub fn push(&mut self, tok: &tokenizers::Tokenizer, tid: u32) -> String {
        self.pending.push(tid);
        let text = tok.decode(&self.pending, false).unwrap_or_default();
        if text.ends_with('\u{FFFD}') && self.pending.len() < 8 {
            return String::new();
        }
        self.pending.clear();
        text
    }

    pub fn finish(&mut self, tok: &tokenizers::Tokenizer) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let text = tok.decode(&self.pending, false).unwrap_or_default();
        self.pending.clear();
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chat_request_accepts_large_output_limits() {
        let base = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(parse_chat_request(&base).unwrap().max_tokens, 16384);

        let large = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 65536,
            "thinking_budget": 16384
        });
        let req = parse_chat_request(&large).unwrap();
        assert_eq!(req.max_tokens, 65536);
        assert_eq!(req.overrides.thinking_budget, Some(16384));

        let max_allowed = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 131072,
            "thinking_budget": 65536
        });
        let req2 = parse_chat_request(&max_allowed).unwrap();
        assert_eq!(req2.max_tokens, 131072);
        assert_eq!(req2.overrides.thinking_budget, Some(65536));

        let over_max = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 131073
        });
        assert!(parse_chat_request(&over_max).is_err());

        let over_think = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "thinking_budget": 65537
        });
        assert!(parse_chat_request(&over_think).is_err());
    }

    #[test]
    fn clamp_max_new_tokens_respects_context_and_cap() {
        assert_eq!(clamp_max_new_tokens(65536, 262144, 10000), 65536);
        assert_eq!(clamp_max_new_tokens(65536, 262144, 240000), 22144);
        assert_eq!(clamp_max_new_tokens(200000, 262144, 1000), 131072);
        assert_eq!(clamp_max_new_tokens(65536, 262144, 262144), 1);
    }

    #[test]
    fn finish_reason_reports_length_on_truncation() {
        assert_eq!(finish_reason(true, false), "length");
        assert_eq!(finish_reason(true, true), "length");
        assert_eq!(finish_reason(false, true), "tool_calls");
        assert_eq!(finish_reason(false, false), "stop");
    }
}
