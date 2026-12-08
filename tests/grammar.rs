//! Native llguidance lazy tool-call grammar against the real captured omp wire tools and the
//! bundle tokenizer (CPU only).

mod common;

use std::sync::{Arc, LazyLock};
use toktrie::TokEnv;
use warpd::sampling::{MaskOutcome, SpecialTokenIds, ToolCallMatcher, ToolGrammarRegistry, build_qwen_xml_tools_lark, build_tok_env};

const VOCAB: usize = 248320;

struct Env {
    tok_env: TokEnv,
    registry: Arc<ToolGrammarRegistry>,
    specials: SpecialTokenIds,
    tools: Vec<serde_json::Value>,
}

static ENV: LazyLock<Env> = LazyLock::new(|| {
    let tok = common::tokenizer().expect("WARPD_BUNDLE_DIR required").clone();
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let end = specials.tool_call_end.unwrap();
    let tok_env = build_tok_env(tok, end, VOCAB).unwrap();
    let registry = Arc::new(ToolGrammarRegistry::new(tok_env.clone(), end).unwrap());
    let tools = common::wire()["tools"].as_array().unwrap().clone();
    Env { tok_env, registry, specials, tools }
});

fn env() -> &'static Env {
    &ENV
}

#[derive(Debug, PartialEq)]
enum Outcome {
    /// Whole text accepted and `</tool_call>` legal afterwards; `forced` = jump-forward tokens.
    Accepted { forced: usize, closed_by_force: bool },
    /// The model's next token was masked out at this byte offset of the text.
    Rejected { at: usize },
}

/// Drive the matcher like a model that wants to emit `text` right after `<tool_call>`.
fn simulate(text: &str) -> Outcome {
    let e = env();
    let tok = common::tokenizer().expect("WARPD_BUNDLE_DIR required");
    let trie = e.tok_env.tok_trie();
    let mut m: ToolCallMatcher = e.registry.get_matcher(&e.tools).unwrap().unwrap();
    // Dormant before <tool_call>: no masking at all.
    let mut logits = vec![0.0f32; VOCAB];
    assert!(matches!(m.apply(&mut logits, e.specials.tool_call_end), MaskOutcome::Inactive));
    assert!(logits.iter().all(|&x| x == 0.0));
    m.on_token_sampled(e.specials.tool_call_start.unwrap(), e.specials.tool_call_start, e.specials.tool_call_end);
    assert!(m.active);

    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut forced_count = 0usize;
    while pos < bytes.len() {
        let rest = std::str::from_utf8(&bytes[pos..]).unwrap();
        let want = tok.encode(rest, false).unwrap().get_ids()[0];
        logits.iter_mut().for_each(|x| *x = 0.0);
        let tid = match m.apply(&mut logits, e.specials.tool_call_end) {
            MaskOutcome::Forced(t) => {
                forced_count += 1;
                t
            }
            MaskOutcome::Masked => {
                if logits[want as usize] == f32::NEG_INFINITY {
                    return Outcome::Rejected { at: pos };
                }
                want
            }
            MaskOutcome::Inactive => panic!("matcher deactivated mid tool call at {pos}"),
        };
        let tb = trie.decode(&[tid]);
        if Some(tid) == e.specials.tool_call_end || !bytes[pos..].starts_with(&tb) {
            // A forced token that diverges from the intended text means the grammar rejected it.
            return Outcome::Rejected { at: pos };
        }
        pos += tb.len();
        m.on_token_sampled(tid, e.specials.tool_call_start, e.specials.tool_call_end);
        assert!(m.active, "matcher deactivated after consuming {:?}", String::from_utf8_lossy(&tb));
    }
    logits.iter_mut().for_each(|x| *x = 0.0);
    let end = e.specials.tool_call_end.unwrap();
    match m.apply(&mut logits, e.specials.tool_call_end) {
        MaskOutcome::Forced(t) => {
            assert_eq!(t, end, "only </tool_call> may follow a complete function block");
            Outcome::Accepted { forced: forced_count + 1, closed_by_force: true }
        }
        MaskOutcome::Masked => {
            assert!(logits[end as usize].is_finite(), "</tool_call> must be legal after </function>");
            Outcome::Accepted { forced: forced_count, closed_by_force: false }
        }
        MaskOutcome::Inactive => panic!("matcher inactive at end"),
    }
}

#[test]
fn grammar_compiles_for_wire_tools() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let e = env();
    let lark = build_qwen_xml_tools_lark(&e.tools);
    assert!(lark.contains("<function=todo>"));
    assert!(lark.contains("(init|start|done|rm|drop|append|view)"), "todo.op enum literal set");
    assert!(lark.contains("<function=wait>\\n</function>"), "property-less tool");
    // Registry caches compiled template parsers by schema.
    let a = e.registry.compile(&e.tools).unwrap();
    let b = e.registry.compile(&e.tools).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
}

#[test]
fn accepts_todo_done_with_task() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let out = simulate(
        "\n<function=todo>\n<parameter=op>\ndone\n</parameter>\n<parameter=task>\nShip the native parser\n</parameter>\n</function>\n",
    );
    assert!(matches!(out, Outcome::Accepted { .. }), "{out:?}");
}

#[test]
fn accepts_multiline_html_rust_content() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let body = "<!doctype html>\n<div class=\"x\">Vec<f32></div>\n<script>if (a < b && c > d) {}</script>\nfn main() {\n    let v: Vec<f32> = vec![1.0];\n    if v.len() < 2 { println!(\"</p></pa\"); }\n}\n";
    let text = format!(
        "\n<function=write>\n<parameter=path>\n/tmp/index.html\n</parameter>\n<parameter=content>\n{body}</parameter>\n</function>\n"
    );
    let out = simulate(&text);
    assert!(matches!(out, Outcome::Accepted { .. }), "{out:?}");
}

#[test]
fn accepts_typed_and_empty_tools() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    assert!(matches!(
        simulate(
            "\n<function=bash>\n<parameter=command>\ncargo test --release\n</parameter>\n<parameter=timeout>\n600\n</parameter>\n<parameter=pty>\nfalse\n</parameter>\n</function>\n"
        ),
        Outcome::Accepted { .. }
    ));
    assert!(matches!(simulate("\n<function=wait>\n</function>\n"), Outcome::Accepted { .. }));
}

#[test]
fn rejects_unknown_tool_yield() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    match simulate("\n<function=yield>\n</function>\n") {
        Outcome::Rejected { at } => assert!(at >= "\n<function".len(), "rejected too early at {at}"),
        other => panic!("yield accepted: {other:?}"),
    }
}

#[test]
fn rejects_unknown_parameter_keys() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let prefix_todo = "\n<function=todo>\n<parameter".len();
    match simulate("\n<function=todo>\n<parameter=i>\nx\n</parameter>\n</function>\n") {
        Outcome::Rejected { at } => assert!(at >= prefix_todo, "todo.i rejected too early at {at}"),
        other => panic!("todo.i accepted: {other:?}"),
    }
    let prefix_write = "\n<function=write>\n<parameter".len();
    match simulate("\n<function=write>\n<parameter=i>\nx\n</parameter>\n</function>\n") {
        Outcome::Rejected { at } => assert!(at >= prefix_write, "write.i rejected too early at {at}"),
        other => panic!("write.i accepted: {other:?}"),
    }
}

#[test]
fn rejects_bogus_enum_value() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let out = simulate("\n<function=todo>\n<parameter=op>\nbogus\n</parameter>\n</function>\n");
    match out {
        Outcome::Rejected { at } => assert!(at >= "\n<function=todo>\n<parameter=op>".len(), "rejected too early at {at}"),
        other => panic!("todo.op=bogus accepted: {other:?}"),
    }
}

#[test]
fn rejects_non_numeric_number_param() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let out = simulate("\n<function=bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\nsoon\n</parameter>\n</function>\n");
    assert!(matches!(out, Outcome::Rejected { .. }), "{out:?}");
}

#[test]
fn jump_forward_tokens_are_produced() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let texts = [
        "\n<function=todo>\n<parameter=op>\ndone\n</parameter>\n<parameter=task>\nShip it\n</parameter>\n</function>\n",
        "\n<function=read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n",
        "\n<function=new_context>\n</function>\n",
    ];
    let mut total = 0;
    for t in texts {
        match simulate(t) {
            Outcome::Accepted { forced, .. } => total += forced,
            other => panic!("{t:?}: {other:?}"),
        }
    }
    eprintln!("jump-forward (forced single-token) steps over {} tool calls: {total}", texts.len());
    assert!(total > 0, "expected single-token jump-forward steps");
}

#[test]
fn closing_tag_deactivates_and_counts() {
    if common::tokenizer().is_none() { eprintln!("skipping: set WARPD_BUNDLE_DIR to run grammar tests"); return; }
    let e = env();
    let mut m = e.registry.get_matcher(&e.tools).unwrap().unwrap();
    let (s, t) = (e.specials.tool_call_start, e.specials.tool_call_end);
    m.on_token_sampled(s.unwrap(), s, t);
    assert!(m.active);
    m.on_token_sampled(t.unwrap(), s, t);
    assert!(!m.active);
    // Re-activation starts a fresh grammar instance (multiple tool calls per turn).
    m.on_token_sampled(s.unwrap(), s, t);
    assert!(m.active);
    assert!(!m.is_complete());
}
