//! Prompt preparation: thinking-route selection + message cleaning + chat template + tokenisation
//! (port of `WarpQwen35Engine.prepare_multimodal_inputs` text path and the server's fast
//! prefix-cached path).

use crate::chat_template::{TemplateOptions, render};
use crate::pyjson::{py_str, py_strip};
use anyhow::{Result, anyhow};
use parking_lot::Mutex;
use serde_json::{Map, Value, json};

pub struct PreparedPrompt {
    pub ids: Vec<u32>,
    pub text: String,
    pub starts_in_think: bool,
    pub route: String,
    pub think_budget: usize,
}

/// Python `_should_escalate_adaptive`.
pub fn should_escalate_adaptive(msgs: &[Value], has_tools: bool) -> (bool, &'static str) {
    if msgs.is_empty() {
        return (false, "routine");
    }
    const ERR: &[&str] = &[
        "\"ok\": false",
        "\"valid\": false",
        "\"passed\": false",
        "\"error\":",
        "error[",
        "error:",
        "fatal error:",
        "undefined reference",
        "segmentation fault",
        "failed",
        "traceback",
        "exception",
        "hard_fails",
        "critique ruthlessly",
        "not valid json",
        "mismatch",
        "wrong answer",
        "assertionerror",
        "bad_links",
        "fail ",
        "could not compile",
    ];
    const ALGO: &[&str] = &[
        "advent of code",
        "part 1",
        "part 2",
        "puzzle input",
        "algorithm",
        "dynamic programming",
        "shortest path",
        "solve this",
        "write a python",
        "step by step",
        "debug",
        "refactor",
        "comfyui",
        "workflow",
    ];
    let text_of = |m: &Value| -> String {
        match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some("text"))
                .map(|p| p.get("text").map(py_str).unwrap_or_default())
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        }
    };
    let start = msgs.len().saturating_sub(2);
    for m in &msgs[start..] {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let low = text_of(m).to_lowercase();
        if (role == "tool" || role == "user") && ERR.iter().any(|mk| low.contains(mk)) {
            return (true, "error_or_critique");
        }
    }
    if has_tools && msgs.len() > 3 {
        return (false, "routine");
    }
    let last_u = msgs.iter().rev().find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user")).map(text_of).unwrap_or_default();
    let n = last_u.chars().count();
    let lu_low = last_u.to_lowercase();
    if (!has_tools && n >= 520) || (n >= 160 && ALGO.iter().any(|a| lu_low.contains(a))) {
        return (true, "complex_reasoning");
    }
    (false, "routine")
}

/// `_clean_msgs_for_qwen(msgs, flatten_lists=True)`.
pub fn clean_msgs_for_qwen(msgs: &[Value]) -> Vec<Value> {
    msgs.iter()
        .map(|m| {
            let mut fm: Map<String, Value> = m.as_object().cloned().unwrap_or_default();
            if fm.get("role").and_then(|r| r.as_str()) == Some("developer") {
                fm.insert("role".into(), json!("system"));
            }
            if let Some(Value::Array(tcs)) = fm.get("tool_calls").cloned()
                && !tcs.is_empty()
            {
                let norm: Vec<Value> = tcs
                    .into_iter()
                    .map(|tc| {
                        let mut tc = tc.as_object().cloned().unwrap_or_default();
                        let mut func = tc.get("function").and_then(|f| f.as_object()).cloned().unwrap_or_default();
                        let args = func.get("arguments").cloned().unwrap_or_else(|| json!({}));
                        let na = match args {
                            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                                Ok(Value::Object(o)) => Value::Object(o),
                                Ok(other) => json!({"value": other}),
                                Err(_) => {
                                    if py_strip(&s).is_empty() {
                                        json!({})
                                    } else {
                                        json!({"raw": s})
                                    }
                                }
                            },
                            Value::Object(o) => Value::Object(o),
                            _ => json!({}),
                        };
                        func.insert("arguments".into(), na);
                        tc.insert("function".into(), Value::Object(func));
                        Value::Object(tc)
                    })
                    .collect();
                fm.insert("tool_calls".into(), Value::Array(norm));
            }
            if let Some(Value::Array(parts)) = fm.get("content").cloned() {
                let flat = parts
                    .iter()
                    .map(|p| match p {
                        Value::Object(o) => o.get("text").map(py_str).unwrap_or_else(|| "[image]".into()),
                        other => py_str(other),
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                fm.insert("content".into(), Value::String(flat));
            }
            if matches!(fm.get("content"), None | Some(Value::Null)) {
                fm.insert("content".into(), Value::String(String::new()));
            }
            Value::Object(fm)
        })
        .collect()
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn template_opts(ct_kw: &Map<String, Value>) -> TemplateOptions {
    TemplateOptions {
        add_generation_prompt: true,
        enable_thinking: ct_kw.get("enable_thinking").map(|v| !matches!(v, Value::Bool(false))),
        add_vision_id: truthy(ct_kw.get("add_vision_id")),
    }
}

/// Prefix string -> token ids cache (the Python server keeps the 3 most recent >= 256-token prefixes).
#[derive(Default)]
pub struct TokPrefixCache {
    entries: Mutex<Vec<(String, Vec<u32>)>>,
}

impl TokPrefixCache {
    pub fn encode(&self, tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
        let best = {
            let e = self.entries.lock();
            e.iter().filter(|(p, _)| text.starts_with(p.as_str())).max_by_key(|(p, _)| p.len()).cloned()
        };
        if let Some((p, ids)) = best {
            let tail = &text[p.len()..];
            let mut out = ids;
            if !tail.is_empty() {
                out.extend(tok.encode(tail, false).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids());
            }
            return Ok(out);
        }
        Ok(tok.encode(text, true).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec())
    }

    pub fn remember(&self, text: &str, ids: &[u32]) {
        if ids.len() < 256 {
            return;
        }
        let mut e = self.entries.lock();
        if e.iter().any(|(p, _)| p == text) {
            return;
        }
        while e.len() >= 3 {
            e.remove(0);
        }
        e.push((text.to_string(), ids.to_vec()));
    }
}

pub struct PromptContext<'a> {
    pub tokenizer: &'a tokenizers::Tokenizer,
    pub default_latent_thinking: bool,
    pub latent_available: bool,
    pub prefix_cache: &'a TokPrefixCache,
}

/// `_prepare_inputs` for text: returns the prompt ids and whether generation starts inside `<think>`.
pub fn prepare_prompt(
    ctx: &PromptContext,
    msgs: &[Value],
    tools: Option<&[Value]>,
    chat_template_kwargs: Option<&Map<String, Value>>,
) -> Result<PreparedPrompt> {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let any_tool_calls = msgs.iter().any(|m| truthy(m.get("tool_calls")));
    let mut ct_kw = chat_template_kwargs.cloned().unwrap_or_default();
    let encode =
        |text: &str| -> Result<Vec<u32>> { Ok(ctx.tokenizer.encode(text, true).map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec()) };

    if has_tools || ctx.default_latent_thinking || any_tool_calls {
        let thinking_mode = ct_kw.remove("thinking_mode").map(|v| py_str(&v)).unwrap_or_default().trim().to_lowercase();
        let explicit_budget = ct_kw
            .remove("think_budget")
            .and_then(|v| match v {
                Value::Number(n) => n.as_f64().map(|x| x as i64),
                Value::String(s) => s.trim().parse::<i64>().ok(),
                Value::Bool(b) => Some(b as i64),
                _ => None,
            })
            .unwrap_or(0)
            .max(0) as usize;
        let explicit_et = ct_kw.contains_key("enable_thinking");
        let mut think_budget = explicit_budget;
        let (do_latent, route): (bool, String) = match thinking_mode.as_str() {
            "latent_ncm" => {
                ct_kw.insert("enable_thinking".into(), json!(true));
                let dl = ctx.latent_available;
                (dl, if dl { "latent_ncm".into() } else { "verbal".into() })
            }
            "verbal" => {
                ct_kw.insert("enable_thinking".into(), json!(true));
                if think_budget == 0 {
                    think_budget = 768;
                }
                (false, "verbal".into())
            }
            "none" | "off" | "direct" => {
                ct_kw.insert("enable_thinking".into(), json!(false));
                (false, "direct".into())
            }
            _ if (thinking_mode == "adaptive" || !explicit_et) && ctx.default_latent_thinking && ctx.latent_available => {
                let (escalate, reason) = should_escalate_adaptive(msgs, has_tools);
                ct_kw.insert("enable_thinking".into(), json!(true));
                if escalate {
                    if think_budget == 0 {
                        think_budget = 768;
                    }
                    (false, format!("adaptive_verbal({reason})"))
                } else {
                    (true, "adaptive_latent".into())
                }
            }
            _ => {
                let verbal = truthy(ct_kw.get("enable_thinking"));
                if verbal && think_budget == 0 {
                    think_budget = 1024;
                }
                (false, if verbal { "verbal".into() } else { "direct".into() })
            }
        };
        let flat = clean_msgs_for_qwen(msgs);
        let text = render(&flat, tools, &template_opts(&ct_kw))?;
        let starts_in_think = !do_latent && text.trim_end().ends_with("<think>");
        let ids = encode(&text)?;
        return Ok(PreparedPrompt { ids, text, starts_in_think, route, think_budget });
    }

    // Fast prefix-cached text-only path.
    let text = render(msgs, None, &template_opts(&ct_kw))?;
    let ids = ctx.prefix_cache.encode(ctx.tokenizer, &text)?;
    let starts_in_think = text.trim_end().ends_with("<think>");
    let route = if starts_in_think { "verbal" } else { "direct" }.to_string();
    Ok(PreparedPrompt { ids, text, starts_in_think, route, think_budget: 0 })
}
