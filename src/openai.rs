//! OpenAI / Atomic-Chat compatibility layer — exact port of `warp_engine/openai_compat.py`:
//! model aliases + loop-depth resolution, multimodal message normalisation (text level),
//! Qwen3.5 XML/JSON `<tool_call>` parsing, `<think>` splitting, the incremental
//! `ThinkAndToolStreamParser`, and llama.cpp-style `timings`.

use crate::pyjson::{dumps, py_str, py_strip};
use base64::Engine;
use rand::Rng;
use serde_json::{Map, Value, json};

pub struct ModelAlias {
    pub id: &'static str,
    pub name: &'static str,
    pub loops: usize,
    pub context_window: usize,
}

pub const MODEL_ALIASES: &[ModelAlias] = &[
    ModelAlias { id: "hua-4b-preview", name: "Hua-4B-preview Looped T=3 + FLM + MOPD (4090M QUIC)", loops: 3, context_window: 262144 },
    ModelAlias { id: "hua-4b-preview-t1", name: "Hua-4B-preview Fast T=1 (4090M QUIC)", loops: 1, context_window: 262144 },
    ModelAlias { id: "qwen35-4b-loop-t3", name: "Hua-4B-preview (alias: qwen35-4b-loop-t3)", loops: 3, context_window: 262144 },
    ModelAlias { id: "qwen35-4b-loop-t1", name: "Hua-4B-preview Fast T=1 (alias: qwen35-4b-loop-t1)", loops: 1, context_window: 262144 },
    ModelAlias { id: "qwen35-4b-loop-run7", name: "Hua-4B-preview (alias: run7)", loops: 3, context_window: 262144 },
];

/// `resolve_loop_depth`: explicit `num_loops` > `reasoning_effort` > model slug > default.
pub fn resolve_loop_depth(model: &str, reasoning_effort: Option<&str>, explicit_loops: Option<i64>, default_loops: usize) -> usize {
    if let Some(n) = explicit_loops {
        return n.clamp(1, 5) as usize;
    }
    if let Some(eff) = reasoning_effort.filter(|e| !e.is_empty()) {
        let eff = eff.trim().to_lowercase();
        match eff.as_str() {
            "none" | "off" | "minimal" => return 1,
            "low" => return 2,
            "medium" | "high" | "xhigh" => return 3,
            _ => {}
        }
    }
    let m = model.trim().to_lowercase();
    if m.ends_with("-t1") || m.contains("fast") {
        return 1;
    }
    if m.ends_with("-t2") {
        return 2;
    }
    if m.ends_with("-t3") {
        return 3;
    }
    default_loops.clamp(1, 5)
}

/// Random `call_<10 hex>` id (Python: `f"call_{uuid.uuid4().hex[:10]}"`).
pub fn new_call_id() -> String {
    let mut rng = rand::rng();
    let v: u64 = rng.random();
    format!("call_{:010x}", v & 0xff_ffff_ffff)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ToolCall {
    pub fn to_json(&self) -> Value {
        json!({"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
    pub fn to_json_indexed(&self, index: usize) -> Value {
        json!({"index": index, "id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
}

const RAW_TEXT_PARAMS: &[&str] = &["content", "text", "input", "code", "body", "command", "query", "message"];

fn is_raw(k: &str) -> bool {
    RAW_TEXT_PARAMS.contains(&k)
}

/// Python `re`'s `$` (no MULTILINE): end of string, or just before a final `\n`.
#[inline]
fn at_dollar(s: &str, i: usize) -> bool {
    i == s.len() || (i + 1 == s.len() && s.as_bytes()[i] == b'\n')
}

/// Find `<tag=([^>]+)>` starting at or after `from`; returns (match_start, name, content_start).
fn find_tag_with_name<'a>(s: &'a str, tag: &str, from: usize) -> Option<(usize, &'a str, usize)> {
    let mut pos = from;
    while let Some(rel) = s[pos..].find(tag) {
        let start = pos + rel;
        let name_start = start + tag.len();
        if let Some(gt) = s[name_start..].find('>')
            && gt >= 1
        {
            return Some((start, &s[name_start..name_start + gt], name_start + gt + 1));
        }
        pos = start + 1;
        while !s.is_char_boundary(pos) {
            pos += 1;
        }
    }
    None
}

#[inline]
fn next_char(s: &str, i: usize) -> usize {
    i + s[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1)
}

/// `re.search(r"<function=([^>]+)>([\s\S]*?)(?:</function>|$)")` + parameter `finditer`.
fn parse_xml_function(raw: &str) -> Option<(String, Map<String, Value>)> {
    let (_, name, body_start) = find_tag_with_name(raw, "<function=", 0)?;
    let mut i = body_start;
    let body_end = loop {
        if raw[i..].starts_with("</function>") || at_dollar(raw, i) {
            break i;
        }
        i = next_char(raw, i);
    };
    let body = &raw[body_start..body_end];
    let mut args = Map::new();
    let mut pos = 0usize;
    while let Some((_, key, v_start)) = find_tag_with_name(body, "<parameter=", pos) {
        // Lazy value: first `</parameter>` (consumed), `(?=<parameter=)` lookahead, or `$`.
        let mut i = v_start;
        let (v_end, next) = loop {
            if body[i..].starts_with("</parameter>") {
                break (i, i + "</parameter>".len());
            }
            if body[i..].starts_with("<parameter=") || at_dollar(body, i) {
                break (i, i);
            }
            i = next_char(body, i);
        };
        pos = next;
        let k = py_strip(key).to_string();
        let mut v = &body[v_start..v_end];
        if let Some(s) = v.strip_prefix('\n') {
            v = s;
        }
        if let Some(s) = v.strip_suffix('\n') {
            v = s;
        }
        if !is_raw(&k) && matches!(py_strip(v), "None" | "null") {
            continue;
        }
        let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()));
        if val.is_null() && !is_raw(&k) {
            continue;
        }
        args.insert(k, val);
    }
    Some((py_strip(name).to_string(), args))
}

fn handle_tool_block(inner: &str) -> Option<ToolCall> {
    let raw = py_strip(inner);
    let mut name = String::new();
    let mut args_str = String::new();
    match serde_json::from_str::<Value>(raw) {
        Ok(obj) => {
            if let Some(o) = obj.as_object().filter(|o| o.contains_key("name")) {
                name = py_str(&o["name"]);
                let raw_args = o.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let args = match raw_args {
                    Value::Object(m) => {
                        Value::Object(m.into_iter().filter(|(k, v)| !v.is_null() && (is_raw(k) || v.as_str() != Some("None"))).collect())
                    }
                    other => other,
                };
                args_str = match args {
                    Value::String(s) => s,
                    other => dumps(&other, false),
                };
            }
        }
        Err(_) => {
            if let Some((n, a)) = parse_xml_function(raw) {
                name = n;
                args_str = dumps(&Value::Object(a), false);
            }
        }
    }
    if name.is_empty() {
        return None;
    }
    Some(ToolCall { id: new_call_id(), name, arguments: args_str })
}

/// `parse_qwen_tool_calls`: strip every `<tool_call>...</tool_call>` block that parses into a call.
pub fn parse_qwen_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let mut out = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("<tool_call>") {
        let start = pos + rel;
        let inner_start = start + "<tool_call>".len();
        let Some(rel_end) = text[inner_start..].find("</tool_call>") else { break };
        let inner_end = inner_start + rel_end;
        let end = inner_end + "</tool_call>".len();
        out.push_str(&text[pos..start]);
        match handle_tool_block(&text[inner_start..inner_end]) {
            Some(tc) => calls.push(tc),
            None => out.push_str(&text[start..end]),
        }
        pos = end;
    }
    out.push_str(&text[pos..]);
    (py_strip(&out).to_string(), calls)
}

fn strip_special_stops(s: &str) -> String {
    s.replace("<|im_end|>", "").replace("<|endoftext|>", "")
}

/// `split_think_and_content`: returns `(reasoning_content, content)`.
pub fn split_think_and_content(text: &str) -> (String, String) {
    let text = strip_special_stops(text);
    if let Some(end_i) = text.find("</think>") {
        let body = text.strip_prefix("<think>").unwrap_or(&text);
        // When text starts with <think>, the optional group consumed it; recompute relative index.
        let (r, rest) = if text.starts_with("<think>") {
            let e = body.find("</think>").expect("closer present");
            (&body[..e], &body[e + "</think>".len()..])
        } else {
            (&text[..end_i], &text[end_i + "</think>".len()..])
        };
        return (py_strip(r).to_string(), py_strip(rest).to_string());
    }
    if text.starts_with("<think>") && text.contains("<tool_call>") {
        let idx = text.find("<tool_call>").unwrap();
        return (py_strip(&text["<think>".len()..idx]).to_string(), py_strip(&text[idx..]).to_string());
    }
    (String::new(), py_strip(&text).to_string())
}

/// One OpenAI streaming `delta`.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

impl Delta {
    pub fn to_json(&self) -> Map<String, Value> {
        let mut m = Map::new();
        match self {
            Delta::Reasoning(s) => {
                m.insert("reasoning_content".into(), Value::String(s.clone()));
            }
            Delta::Content(s) => {
                m.insert("content".into(), Value::String(s.clone()));
            }
            Delta::ToolCall { index, call } => {
                m.insert("tool_calls".into(), Value::Array(vec![call.to_json_indexed(*index)]));
            }
        }
        m
    }
}

/// Byte offset of the start of the last `n` chars (Python `s[-n:]`).
fn tail_start(s: &str, n: usize) -> usize {
    let mut idx = s.len();
    for (count, (i, _)) in s.char_indices().rev().enumerate() {
        if count == n {
            break;
        }
        idx = i;
    }
    idx
}

/// Incremental parser turning raw Qwen3.5 token text into OpenAI deltas.
#[derive(Debug, Default)]
pub struct ThinkAndToolStreamParser {
    pub in_think: bool,
    pub in_tool: bool,
    buf: String,
    tool_buf: String,
    pub emitted_tool_calls: Vec<ToolCall>,
}

impl ThinkAndToolStreamParser {
    pub fn new(starts_in_think: bool) -> Self {
        Self { in_think: starts_in_think, ..Default::default() }
    }

    fn emit_tool_calls(&mut self, text: &str, out: &mut Vec<Delta>) {
        let (_, tcs) = parse_qwen_tool_calls(text);
        for tc in tcs {
            let idx = self.emitted_tool_calls.len();
            self.emitted_tool_calls.push(tc.clone());
            out.push(Delta::ToolCall { index: idx, call: tc });
        }
    }

    pub fn feed(&mut self, piece: &str) -> Vec<Delta> {
        let mut deltas = Vec::new();
        let piece = strip_special_stops(piece);
        if piece.is_empty() {
            return deltas;
        }
        self.buf.push_str(&piece);
        while !self.buf.is_empty() {
            if self.in_think {
                let end_i = self.buf.find("</think>");
                let tci = self.buf.find("<tool_call>");
                if let Some(t) = tci.filter(|&t| end_i.is_none_or(|e| t < e)) {
                    if t > 0 {
                        deltas.push(Delta::Reasoning(self.buf[..t].to_string()));
                    }
                    self.buf = self.buf[t + "<tool_call>".len()..].to_string();
                    self.in_think = false;
                    self.in_tool = true;
                    self.tool_buf.clear();
                    continue;
                }
                if let Some(e) = end_i {
                    if e > 0 {
                        deltas.push(Delta::Reasoning(self.buf[..e].to_string()));
                    }
                    self.buf = self.buf[e + "</think>".len()..].trim_start_matches('\n').to_string();
                    self.in_think = false;
                    continue;
                }
                if self.buf.chars().count() > 11 {
                    let cut = tail_start(&self.buf, 11);
                    deltas.push(Delta::Reasoning(self.buf[..cut].to_string()));
                    self.buf = self.buf[cut..].to_string();
                }
                break;
            }
            if self.in_tool {
                if let Some(e) = self.buf.find("</tool_call>") {
                    self.tool_buf.push_str(&self.buf[..e]);
                    self.buf = self.buf[e + "</tool_call>".len()..].trim_start_matches('\n').to_string();
                    self.in_tool = false;
                    let text = format!("<tool_call>{}</tool_call>", self.tool_buf);
                    self.tool_buf.clear();
                    self.emit_tool_calls(&text, &mut deltas);
                    continue;
                }
                break;
            }
            let ti = self.buf.find("<think>");
            let tci = self.buf.find("<tool_call>");
            let bfi = self.buf.find("<function=");
            if let Some(t) = ti.filter(|&t| tci.is_none_or(|c| t < c) && bfi.is_none_or(|b| t < b)) {
                if t > 0 {
                    deltas.push(Delta::Content(self.buf[..t].to_string()));
                }
                self.buf = self.buf[t + "<think>".len()..].to_string();
                self.in_think = true;
                continue;
            }
            if let Some(c) = tci.filter(|&c| bfi.is_none_or(|b| c < b)) {
                if c > 0 {
                    deltas.push(Delta::Content(self.buf[..c].to_string()));
                }
                self.buf = self.buf[c + "<tool_call>".len()..].to_string();
                self.in_tool = true;
                self.tool_buf.clear();
                continue;
            }
            if let Some(b) = bfi {
                if b > 0 {
                    deltas.push(Delta::Content(self.buf[..b].to_string()));
                }
                self.buf = self.buf[b..].to_string();
                self.in_tool = true;
                self.tool_buf.clear();
                continue;
            }
            // Hold back a tail that could be a partial tag.
            let mut hold = 0usize;
            let nchars = self.buf.chars().count();
            for tag in ["<think>", "<tool_call>", "</think>", "<function="] {
                let kmax = nchars.min(tag.len() - 1);
                for k in (1..=kmax).rev() {
                    if self.buf.ends_with(&tag[..k]) {
                        hold = hold.max(k);
                        break;
                    }
                }
            }
            if hold > 0 {
                let cut = self.buf.len() - hold; // held tail is ASCII
                let emit = self.buf[..cut].to_string();
                self.buf = self.buf[cut..].to_string();
                if !emit.is_empty() {
                    deltas.push(Delta::Content(emit));
                }
                break;
            }
            deltas.push(Delta::Content(std::mem::take(&mut self.buf)));
            break;
        }
        deltas
    }

    pub fn flush(&mut self) -> Vec<Delta> {
        let mut deltas = Vec::new();
        if self.in_tool && (!self.tool_buf.is_empty() || !self.buf.is_empty()) {
            let text = format!("<tool_call>{}{}</tool_call>", self.tool_buf, self.buf);
            self.emit_tool_calls(&text, &mut deltas);
            self.tool_buf.clear();
            self.buf.clear();
            self.in_tool = false;
            return deltas;
        }
        if !self.buf.is_empty() {
            let b = std::mem::take(&mut self.buf);
            deltas.push(if self.in_think { Delta::Reasoning(b) } else { Delta::Content(b) });
        }
        deltas
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// llama.cpp-compatible `timings` block.
pub fn format_timings(
    prompt_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    decode_tok_s: f64,
    prefill_tok_s: f64,
    cached_tokens: usize,
) -> Value {
    let pred_ms = if completion_tokens > 1 { ((completion_tokens.max(2) - 1) as f64 / decode_tok_s.max(1e-3)) * 1000.0 } else { 0.0 };
    json!({
        "prompt_n": prompt_tokens.saturating_sub(cached_tokens),
        "prompt_ms": round2(ttft_ms),
        "prompt_per_second": round2(prefill_tok_s),
        "predicted_n": completion_tokens,
        "predicted_ms": round2(pred_ms),
        "predicted_per_second": round2(decode_tok_s),
        "cache_n": cached_tokens,
    })
}

/// Result of `extract_multimodal_messages` at the text level (no vision/audio encoders natively).
pub struct ExtractedMessages {
    pub messages: Vec<Value>,
    pub vision_frames: usize,
    pub audio_chunks: usize,
}

fn decode_data_url(url: &str) -> Option<Vec<u8>> {
    let (_, b64) = url.strip_prefix("data:")?.split_once(',')?;
    base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
}

/// Normalise tool-call `arguments` (JSON string -> dict without nulls) like `extract_multimodal_messages`.
fn normalize_tool_calls(tcs: &[Value]) -> Vec<Value> {
    tcs.iter()
        .map(|tc| {
            let mut tc = tc.clone();
            let mut func = tc.get("function").and_then(|f| f.as_object()).cloned().unwrap_or_default();
            let args = func.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let new_args = match args {
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(Value::Object(m)) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).collect()),
                    Ok(other) => json!({"value": other}),
                    Err(_) => {
                        if py_strip(&s).is_empty() {
                            json!({})
                        } else {
                            json!({"raw": s})
                        }
                    }
                },
                Value::Object(m) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).collect()),
                _ => json!({}),
            };
            func.insert("arguments".into(), new_args);
            if let Some(o) = tc.as_object_mut() {
                o.insert("function".into(), Value::Object(func));
            }
            tc
        })
        .collect()
}

const AUDIO_MARKER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// Port of `extract_multimodal_messages` (media are validated/decoded but only their prompt
/// markers survive: the native daemon has no vision/audio towers, matching the Python engine
/// when `warp_vision`/`warp_audio_omni` fail to load).
pub fn extract_multimodal_messages(raw: &[Value]) -> ExtractedMessages {
    let mut msgs = Vec::with_capacity(raw.len());
    let (mut n_vis, mut n_aud) = (0usize, 0usize);
    for msg in raw {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let mut entry = Map::new();
        entry.insert("role".into(), Value::String(if role == "developer" { "system".into() } else { role.to_string() }));
        if let Some(Value::Array(tcs)) = msg.get("tool_calls")
            && !tcs.is_empty()
        {
            entry.insert("tool_calls".into(), Value::Array(normalize_tool_calls(tcs)));
        }
        for k in ["tool_call_id", "name"] {
            if let Some(v) = msg.get(k) {
                let truthy = match v {
                    Value::Null => false,
                    Value::String(s) => !s.is_empty(),
                    Value::Bool(b) => *b,
                    _ => true,
                };
                if truthy {
                    entry.insert(k.into(), v.clone());
                }
            }
        }
        match msg.get("content") {
            None | Some(Value::Null) => {
                entry.insert("content".into(), Value::String(String::new()));
            }
            Some(Value::String(s)) => {
                entry.insert("content".into(), Value::String(s.clone()));
            }
            Some(Value::Array(items)) => {
                let mut parts: Vec<Value> = Vec::new();
                let mut text_only: Vec<String> = Vec::new();
                let mut has_vision = false;
                let push_text = |parts: &mut Vec<Value>, text_only: &mut Vec<String>, t: String| {
                    parts.push(json!({"type": "text", "text": t.clone()}));
                    text_only.push(t);
                };
                for item in items {
                    let Some(obj) = item.as_object() else {
                        push_text(&mut parts, &mut text_only, py_str(item));
                        continue;
                    };
                    let itype = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match itype {
                        "text" => push_text(&mut parts, &mut text_only, obj.get("text").map(py_str).unwrap_or_default()),
                        "image_url" | "image" => {
                            let url = match obj.get("image_url") {
                                Some(Value::Object(o)) => o.get("url").map(py_str).unwrap_or_default(),
                                Some(Value::String(s)) => s.clone(),
                                _ => obj.get("url").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                            };
                            if url.starts_with("data:") {
                                if decode_data_url(&url).is_some() {
                                    n_vis += 1;
                                    parts.push(json!({"type": "image"}));
                                    has_vision = true;
                                } else {
                                    push_text(&mut parts, &mut text_only, "[vision_image_decode_failed]".into());
                                }
                            } else {
                                push_text(&mut parts, &mut text_only, "[vision_image_attached]".into());
                            }
                        }
                        "video_url" | "video" | "input_video" => {
                            let url = match (obj.get("video_url"), obj.get("input_video")) {
                                (Some(Value::Object(o)), _) => o.get("url").map(py_str).unwrap_or_default(),
                                (Some(Value::String(s)), _) => s.clone(),
                                (_, Some(Value::Object(o))) => o
                                    .get("data")
                                    .filter(|d| d.as_str().is_some_and(|s| !s.is_empty()))
                                    .or_else(|| o.get("url"))
                                    .map(py_str)
                                    .unwrap_or_default(),
                                _ => obj.get("url").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                            };
                            let ok = if url.starts_with("data:") {
                                decode_data_url(&url).is_some_and(|b| !b.is_empty())
                            } else if !url.is_empty() && !url.starts_with("http") {
                                base64::engine::general_purpose::STANDARD.decode(url.trim()).is_ok_and(|b| !b.is_empty())
                            } else {
                                false
                            };
                            if ok {
                                n_vis += 1;
                                parts.push(json!({"type": "image"}));
                                has_vision = true;
                            } else {
                                push_text(&mut parts, &mut text_only, "[video_decode_failed]".into());
                            }
                        }
                        "input_audio" | "audio" | "audio_url" => {
                            let aud = obj.get("input_audio").and_then(|a| a.as_object()).unwrap_or(obj);
                            let b64 = aud.get("data").map(py_str).unwrap_or_default();
                            let url = aud
                                .get("url")
                                .map(py_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| obj.get("audio_url").and_then(|a| a.get("url")).map(py_str).unwrap_or_default());
                            let decoded = if !b64.is_empty() {
                                base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
                            } else if url.starts_with("data:") {
                                decode_data_url(&url)
                            } else {
                                None
                            };
                            if decoded.is_some_and(|b| !b.is_empty()) {
                                n_aud += 1;
                            }
                            push_text(&mut parts, &mut text_only, AUDIO_MARKER.into());
                        }
                        _ => {}
                    }
                }
                entry.insert("content".into(), if has_vision { Value::Array(parts) } else { Value::String(text_only.join("\n")) });
            }
            Some(other) => {
                entry.insert("content".into(), Value::String(py_str(other)));
            }
        }
        msgs.push(Value::Object(entry));
    }
    ExtractedMessages { messages: msgs, vision_frames: n_vis, audio_chunks: n_aud }
}
