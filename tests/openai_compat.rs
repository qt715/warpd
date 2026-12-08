//! Parity with `warp_engine/openai_compat.py` + the HF chat template (golden fixtures produced by
//! `tools/gen_golden.py` from the Python reference). CPU only.

mod common;

use serde_json::{Value, json};
use warpd::chat_template::{TemplateOptions, render};
use warpd::openai::*;
use warpd::pyjson::{dumps, py_float_repr};
use warpd::server::IncrementalDecoder;
use warpd::server::prompt::{clean_msgs_for_qwen, should_escalate_adaptive};

fn opts(kwargs: &Value) -> TemplateOptions {
    TemplateOptions {
        add_generation_prompt: true,
        enable_thinking: kwargs.get("enable_thinking").map(|v| !matches!(v, Value::Bool(false))),
        add_vision_id: false,
    }
}

#[test]
fn chat_template_renders_byte_identical() {
    let g = common::golden();
    for c in g["template_cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let msgs = c["messages"].as_array().unwrap();
        let tools = c["tools"].as_array().map(|t| t.as_slice());
        let got = render(msgs, tools, &opts(&c["kwargs"])).unwrap();
        let want = c["rendered"].as_str().unwrap();
        if got != want {
            let i = got.bytes().zip(want.bytes()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            panic!(
                "{name}: render mismatch at byte {i}\n got: {:?}\nwant: {:?}",
                &got[i.saturating_sub(60)..(i + 60).min(got.len())],
                &want[i.saturating_sub(60)..(i + 60).min(want.len())]
            );
        }
    }
}

#[test]
fn chat_template_token_ids_match_hf_tokenizer() {
    let g = common::golden();
    let Some(tok) = common::tokenizer() else { eprintln!("skipping: set WARPD_BUNDLE_DIR"); return; };
    for c in g["template_cases"].as_array().unwrap() {
        let ids: Vec<u32> = tok.encode(c["rendered"].as_str().unwrap(), true).unwrap().get_ids().to_vec();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, want, "{}", c["name"]);
    }
}

#[test]
fn captured_wire_end_to_end_prompt_matches_python() {
    // Rust extract_multimodal_messages + _clean_msgs_for_qwen + template == Python pipeline.
    let g = common::golden();
    let wire = common::wire();
    let ex = extract_multimodal_messages(wire["messages"].as_array().unwrap());
    let cleaned = clean_msgs_for_qwen(&ex.messages);
    let case = g["template_cases"].as_array().unwrap().iter().find(|c| c["name"] == "captured_omp_wire").unwrap();
    let got = render(&cleaned, Some(wire["tools"].as_array().unwrap()), &opts(&case["kwargs"])).unwrap();
    assert_eq!(got, case["rendered"].as_str().unwrap());
}

#[test]
fn extract_multimodal_matches_python() {
    let g = common::golden();
    let raw = json!([
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}, {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1, \"b\": null}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "res", "name": "f"},
    ]);
    let ex = extract_multimodal_messages(raw.as_array().unwrap());
    assert_eq!(Value::Array(ex.messages), g["extract_case"]);
    assert_eq!(ex.vision_frames, 1);
    assert_eq!(ex.audio_chunks, 1);
}

#[test]
fn tool_call_parsing_matches_python() {
    let g = common::golden();
    for c in g["parse_cases"].as_array().unwrap() {
        let (cleaned, tcs) = parse_qwen_tool_calls(c["input"].as_str().unwrap());
        assert_eq!(cleaned, c["cleaned"].as_str().unwrap(), "input {:?}", c["input"]);
        let got: Vec<Value> = tcs.iter().map(|t| json!({"name": t.name, "arguments": t.arguments})).collect();
        assert_eq!(Value::Array(got), c["tool_calls"], "input {:?}", c["input"]);
        for t in &tcs {
            assert!(t.id.starts_with("call_") && t.id.len() == 15);
        }
    }
}

#[test]
fn split_think_matches_python() {
    let g = common::golden();
    for c in g["split_cases"].as_array().unwrap() {
        let (r, content) = split_think_and_content(c["input"].as_str().unwrap());
        assert_eq!(json!([r, content]), c["out"], "input {:?}", c["input"]);
    }
}

fn delta_json(d: &Delta) -> Value {
    match d {
        Delta::Reasoning(s) => json!({"reasoning_content": s}),
        Delta::Content(s) => json!({"content": s}),
        Delta::ToolCall { index, call } => json!({"tool_calls": {"index": index, "name": call.name, "arguments": call.arguments}}),
    }
}

#[test]
fn stream_parser_matches_python_per_token() {
    let g = common::golden();
    for c in g["stream_cases"].as_array().unwrap() {
        let mut p = ThinkAndToolStreamParser::new(c["starts_in_think"].as_bool().unwrap());
        let mut got = Vec::new();
        for piece in c["pieces"].as_array().unwrap() {
            got.extend(p.feed(piece.as_str().unwrap()).iter().map(delta_json));
        }
        got.extend(p.flush().iter().map(delta_json));
        assert_eq!(Value::Array(got), c["deltas"], "text {:?}", c["text"]);
    }
}

#[test]
fn streaming_and_non_streaming_agree() {
    // The concatenated streaming deltas carry the same reasoning/content/tool calls as the
    // non-streaming split_think_and_content + parse_qwen_tool_calls path.
    let Some(tok) = common::tokenizer() else { eprintln!("skipping: set WARPD_BUNDLE_DIR"); return; };
    let text = "Plan: read the file first.\n</think>\n\nI will read it.<tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>";
    let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
    let mut dec = IncrementalDecoder::default();
    let mut p = ThinkAndToolStreamParser::new(true);
    let (mut rc, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut absorb = |ds: Vec<Delta>| {
        for d in ds {
            match d {
                Delta::Reasoning(s) => rc.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall { call, .. } => calls.push((call.name, call.arguments)),
            }
        }
    };
    for id in ids {
        absorb(p.feed(&dec.push(tok, id)));
    }
    absorb(p.feed(&dec.finish(tok)));
    absorb(p.flush());
    let (nrc, ncontent) = split_think_and_content(&format!("<think>{text}"));
    let (ncontent, ncalls) = parse_qwen_tool_calls(&ncontent);
    assert_eq!(rc.trim(), nrc);
    assert_eq!(content.trim(), ncontent);
    assert_eq!(calls, ncalls.into_iter().map(|c| (c.name, c.arguments)).collect::<Vec<_>>());
}

#[test]
fn loop_depth_and_timings_match_python() {
    let g = common::golden();
    for c in g["loop_cases"].as_array().unwrap() {
        let got = resolve_loop_depth(c["model"].as_str().unwrap(), c["effort"].as_str(), c["loops"].as_i64(), 3);
        assert_eq!(got as u64, c["out"].as_u64().unwrap(), "{c}");
    }
    for c in g["timing_cases"].as_array().unwrap() {
        let a = c["args"].as_array().unwrap();
        let got = format_timings(
            a[0].as_u64().unwrap() as usize,
            a[1].as_u64().unwrap() as usize,
            a[2].as_f64().unwrap(),
            a[3].as_f64().unwrap(),
            a[4].as_f64().unwrap(),
            a[5].as_u64().unwrap() as usize,
        );
        for (k, v) in c["out"].as_object().unwrap() {
            let (gv, wv) = (got[k].as_f64().unwrap(), v.as_f64().unwrap());
            assert!((gv - wv).abs() < 1e-9, "{k}: {gv} vs {wv}");
        }
    }
}

#[test]
fn python_json_and_float_repr() {
    assert_eq!(py_float_repr(1.0), "1.0");
    assert_eq!(py_float_repr(1e-05), "1e-05");
    assert_eq!(py_float_repr(1e16), "1e+16");
    assert_eq!(py_float_repr(123456.789), "123456.789");
    assert_eq!(py_float_repr(0.0001), "0.0001");
    assert_eq!(py_float_repr(-2.5e-7), "-2.5e-07");
    assert_eq!(dumps(&json!({"a": [1, 2.5, null, true], "é": "x\ny"}), false), "{\"a\": [1, 2.5, null, true], \"é\": \"x\\ny\"}");
    assert_eq!(dumps(&json!("é🚀"), true), "\"\\u00e9\\ud83d\\ude80\"");
}

#[test]
fn adaptive_thinking_router() {
    let tools = true;
    let err = vec![json!({"role": "user", "content": "go"}), json!({"role": "tool", "content": "error: could not compile"})];
    assert_eq!(should_escalate_adaptive(&err, tools), (true, "error_or_critique"));
    let long_tool_session: Vec<Value> = (0..5).map(|i| json!({"role": "user", "content": format!("step {i}")})).collect();
    assert_eq!(should_escalate_adaptive(&long_tool_session, tools), (false, "routine"));
    let algo = vec![json!({"role": "user", "content": format!("Solve this dynamic programming puzzle step by step: {}", "x".repeat(140))})];
    assert_eq!(should_escalate_adaptive(&algo, false), (true, "complex_reasoning"));
    assert_eq!(should_escalate_adaptive(&[json!({"role": "user", "content": "hi"})], false), (false, "routine"));
}
