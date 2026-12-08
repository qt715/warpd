//! Exact native renderer for the bundle's Qwen3.5 `chat_template.jinja` (as rendered by
//! `transformers` `apply_chat_template`): system / user / assistant (`reasoning_content`,
//! `<think>` splitting, XML `tool_calls`) / tool (`<tool_response>`) and OpenAI `tools`.

use crate::pyjson::{dumps, py_str, py_strip};
use anyhow::{Result, bail};
use serde_json::Value;

const TOOLS_HEADER: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_FOOTER: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

#[derive(Debug, Clone, Default)]
pub struct TemplateOptions {
    pub add_generation_prompt: bool,
    /// `None` = undefined in the template context.
    pub enable_thinking: Option<bool>,
    pub add_vision_id: bool,
}

struct Counters {
    image: usize,
    video: usize,
}

/// Jinja-style probe of one content item: (`key in item`, `item.type`, `item.text`).
type ItemProbe<'a> = (Box<dyn Fn(&str) -> bool + 'a>, Option<&'a str>, Option<String>);

fn render_content(content: Option<&Value>, count: bool, is_system: bool, add_vision_id: bool, c: &mut Counters) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(items)) => {
            let mut out = String::new();
            for item in items {
                let (has, ty, text): ItemProbe = match item {
                    Value::Object(m) => {
                        (Box::new(move |k: &str| m.contains_key(k)), m.get("type").and_then(|t| t.as_str()), m.get("text").map(py_str))
                    }
                    Value::String(s) => {
                        let s2 = s.clone();
                        (Box::new(move |k: &str| s2.contains(k)), None, None)
                    }
                    _ => bail!("Unexpected item type in content."),
                };
                if has("image") || has("image_url") || ty == Some("image") {
                    if is_system {
                        bail!("System message cannot contain images.");
                    }
                    if count {
                        c.image += 1;
                    }
                    if add_vision_id {
                        out.push_str(&format!("Picture {}: ", c.image));
                    }
                    out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else if has("video") || ty == Some("video") {
                    if is_system {
                        bail!("System message cannot contain videos.");
                    }
                    if count {
                        c.video += 1;
                    }
                    if add_vision_id {
                        out.push_str(&format!("Video {}: ", c.video));
                    }
                    out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                } else if has("text") {
                    out.push_str(&text.unwrap_or_default());
                } else {
                    bail!("Unexpected item type in content.");
                }
            }
            Ok(out)
        }
        Some(_) => bail!("Unexpected content type."),
    }
}

fn role(m: &Value) -> &str {
    m.get("role").and_then(|r| r.as_str()).unwrap_or("")
}

/// Render `messages` (+ optional OpenAI `tools`) exactly like the Jinja template.
pub fn render(messages: &[Value], tools: Option<&[Value]>, opts: &TemplateOptions) -> Result<String> {
    if messages.is_empty() {
        bail!("No messages provided.");
    }
    let mut c = Counters { image: 0, video: 0 };
    let mut out = String::new();
    let avid = opts.add_vision_id;

    match tools.filter(|t| !t.is_empty()) {
        Some(tools) => {
            out.push_str("<|im_start|>system\n");
            out.push_str(TOOLS_HEADER);
            for t in tools {
                out.push('\n');
                out.push_str(&dumps(t, false));
            }
            out.push_str("\n</tools>");
            out.push_str(TOOLS_FOOTER);
            if role(&messages[0]) == "system" {
                let content = render_content(messages[0].get("content"), false, true, avid, &mut c)?;
                let content = py_strip(&content);
                if !content.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(content);
                }
            }
            out.push_str("<|im_end|>\n");
        }
        None => {
            if role(&messages[0]) == "system" {
                let content = render_content(messages[0].get("content"), false, true, avid, &mut c)?;
                out.push_str("<|im_start|>system\n");
                out.push_str(py_strip(&content));
                out.push_str("<|im_end|>\n");
            }
        }
    }

    // Locate the last real user query (not a pure <tool_response> wrapper).
    let mut multi_step_tool = true;
    let mut last_query_index = messages.len() - 1;
    for (index, m) in messages.iter().enumerate().rev() {
        if multi_step_tool && role(m) == "user" {
            let content = render_content(m.get("content"), false, false, avid, &mut c)?;
            let content = py_strip(&content);
            if !(content.starts_with("<tool_response>") && content.ends_with("</tool_response>")) {
                multi_step_tool = false;
                last_query_index = index;
            }
        }
    }
    if multi_step_tool {
        bail!("No user query found in messages.");
    }

    let n = messages.len();
    for (idx, m) in messages.iter().enumerate() {
        let rendered = render_content(m.get("content"), true, false, avid, &mut c)?;
        let mut content = py_strip(&rendered).to_string();
        match role(m) {
            "system" => {
                if idx != 0 {
                    bail!("System message must be at the beginning.");
                }
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let mut reasoning = String::new();
                if let Some(Value::String(rc)) = m.get("reasoning_content") {
                    reasoning = rc.clone();
                } else if content.contains("</think>") {
                    let before = content.split("</think>").next().unwrap_or("");
                    let before = before.trim_end_matches('\n');
                    reasoning = before.rsplit("<think>").next().unwrap_or("").trim_start_matches('\n').to_string();
                    content = content.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n').to_string();
                }
                let reasoning = py_strip(&reasoning);
                if idx > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning);
                    out.push_str("\n</think>\n\n");
                    out.push_str(&content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&content);
                }
                if let Some(Value::Array(tcs)) = m.get("tool_calls") {
                    for (ti, tc) in tcs.iter().enumerate() {
                        let tc = tc.get("function").unwrap_or(tc);
                        let name = match tc.get("name") {
                            Some(Value::String(s)) => s.as_str(),
                            _ => bail!("tool_call.name is undefined"),
                        };
                        if ti == 0 {
                            if !py_strip(&content).is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");
                        match tc.get("arguments") {
                            None => {}
                            Some(Value::Object(args)) => {
                                for (k, v) in args {
                                    out.push_str("<parameter=");
                                    out.push_str(k);
                                    out.push_str(">\n");
                                    match v {
                                        Value::Object(_) | Value::Array(_) => out.push_str(&dumps(v, false)),
                                        other => out.push_str(&py_str(other)),
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                            Some(_) => bail!("tool_call.arguments must be a mapping"),
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                if idx > 0 && role(&messages[idx - 1]) != "tool" {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>");
                if idx + 1 < n {
                    if role(&messages[idx + 1]) != "tool" {
                        out.push_str("<|im_end|>\n");
                    }
                } else {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => bail!("Unexpected message role."),
        }
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if opts.enable_thinking == Some(false) {
            out.push_str("<think>\n\n</think>\n\n");
        } else {
            out.push_str("<think>\n");
        }
    }
    Ok(out)
}
