//! Sampler parity tests (CPU only): DRY vs the Python reference, sequence-breaker protection,
//! top-k / min-p / top-n-sigma / adaptive-p, thinking budget, phase-aware temperature split,
//! no-tools `<tool_call>` block, and `SamplingParams.from_env_defaults`.

mod common;

use rand::SeedableRng;
use rand::rngs::SmallRng;
use std::collections::{HashMap, HashSet};
use warpd::sampling::*;

const V: usize = 64;
const THINK_START: u32 = 50;
const THINK_END: u32 = 51;
const TOOL_START: u32 = 52;
const TOOL_END: u32 = 53;
const NEWLINE: u32 = 60;

fn specials() -> SpecialTokenIds {
    SpecialTokenIds {
        think_start: Some(THINK_START),
        think_end: Some(THINK_END),
        tool_call_start: Some(TOOL_START),
        tool_call_end: Some(TOOL_END),
        im_end: Some(61),
        dry_breakers: HashSet::from([NEWLINE, THINK_START, THINK_END, TOOL_START, TOOL_END]),
    }
}

/// Plain params: no penalties, no truncation unless set by the test.
fn base(temp: f32) -> SamplingParams {
    SamplingParams {
        temperature: temp,
        code_temperature: None,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        top_n_sigma: -1.0,
        adaptive_target: -1.0,
        presence_penalty: 0.0,
        dry_multiplier: 0.0,
        has_tools: true,
        ..SamplingParams::default()
    }
}

fn sample(logits: &[f32], p: &SamplingParams, st: &mut SamplingState, recent: Option<&[u32]>, rng: &mut SmallRng) -> u32 {
    let mut scratch = SamplerScratch::new(logits.len());
    scratch.load_f32(logits);
    sample_next_token(&mut scratch, p, st, &specials(), recent, rng)
}

fn histogram(logits: &[f32], p: &SamplingParams, n: usize, seed: u64) -> HashMap<u32, usize> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut h = HashMap::new();
    let mut scratch = SamplerScratch::new(logits.len());
    let sp = specials();
    for _ in 0..n {
        let mut st = SamplingState::new(false, None);
        scratch.load_f32(logits);
        *h.entry(sample_next_token(&mut scratch, p, &mut st, &sp, None, &mut rng)).or_insert(0) += 1;
    }
    h
}

#[test]
fn dry_matches_python_reference() {
    let g = common::golden();
    let cases = g["dry_cases"].as_array().unwrap();
    assert!(cases.len() >= 30);
    for (ci, c) in cases.iter().enumerate() {
        let seq: Vec<u32> = c["seq"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let breakers: HashSet<u32> = c["breakers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let cfg = DryConfig {
            multiplier: c["dry_multiplier"].as_f64().unwrap() as f32,
            base: c["dry_base"].as_f64().unwrap() as f32,
            allowed_length: c["dry_allowed_length"].as_u64().unwrap() as usize,
            penalty_last_n: c["dry_penalty_last_n"].as_u64().unwrap() as usize,
        };
        let (mut scratch, mut out) = (Vec::new(), Vec::new());
        compute_dry_penalties(&seq, &cfg, &breakers, &mut scratch, &mut out);
        let want: HashMap<u32, f64> =
            c["penalties"].as_object().unwrap().iter().map(|(k, v)| (k.parse().unwrap(), v.as_f64().unwrap())).collect();
        let got: HashMap<u32, f64> = out.iter().map(|&(t, p)| (t, p as f64)).collect();
        assert_eq!(got.len(), want.len(), "case {ci}: penalty key sets differ: got {got:?} want {want:?}");
        for (t, p) in want {
            let gp = got[&t];
            assert!((gp - p).abs() <= 1e-4 * p.abs().max(1.0), "case {ci} token {t}: {gp} vs {p}");
        }
    }
}

#[test]
fn dry_suppresses_ngram_and_respects_breakers() {
    let cfg = DryConfig { multiplier: 0.8, base: 1.75, allowed_length: 2, penalty_last_n: 1024 };
    let breakers = HashSet::from([NEWLINE]);
    let (mut s, mut out) = (Vec::new(), Vec::new());
    // "1 2 3 4 ... 1 2 3" -> continuing with 4 repeats a 3-gram: penalty 0.8 * 1.75^(3-2).
    compute_dry_penalties(&[1, 2, 3, 4, 9, 1, 2, 3], &cfg, &breakers, &mut s, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, 4);
    assert!((out[0].1 - 0.8 * 1.75).abs() < 1e-6);
    // A breaker as the last token disables DRY entirely.
    compute_dry_penalties(&[1, 2, NEWLINE, 1, 2, NEWLINE], &cfg, &breakers, &mut s, &mut out);
    assert!(out.is_empty());
    // Breakers inside the history stop the backwards match extension.
    compute_dry_penalties(&[7, 1, 2, 5, 7, NEWLINE, 2], &cfg, &breakers, &mut s, &mut out);
    // tail "2": prior "2" at idx 2 followed by 5; match extension: win[1]=1 vs win[5]=NEWLINE -> stops at 1 (< allowed)
    assert!(out.is_empty());
    // Candidates that are breakers are never penalised.
    compute_dry_penalties(&[3, 4, NEWLINE, 9, 3, 4], &cfg, &breakers, &mut s, &mut out);
    assert!(out.is_empty());

    // End-to-end: DRY flips the greedy-equivalent choice when the repeat continuation would win.
    let mut logits = vec![-10.0f32; V];
    logits[4] = 2.0;
    logits[5] = 1.5;
    let mut p = base(1.0);
    p.top_k = 1; // deterministic: the best token after penalties
    p.dry_multiplier = 0.8;
    let mut st = SamplingState::new(false, None);
    let mut rng = SmallRng::seed_from_u64(1);
    let recent = [1u32, 2, 3, 4, 9, 1, 2, 3, 4, 9, 1, 2, 3];
    let t = sample(&logits, &p, &mut st, Some(&recent), &mut rng);
    assert_eq!(t, 5, "DRY must penalise the 4th repeat of the n-gram");
    assert_eq!(st.dry_penalized_steps, 1);
}

#[test]
fn top_k_restricts_support() {
    let logits: Vec<f32> = (0..V)
        .map(|i| {
            (i % 7) as f32 * 0.1
                + if i == 10 {
                    3.0
                } else if i == 20 {
                    2.9
                } else {
                    0.0
                }
        })
        .collect();
    let mut p = base(5.0);
    p.top_k = 2;
    let h = histogram(&logits, &p, 4000, 7);
    assert_eq!(h.keys().copied().collect::<HashSet<_>>(), HashSet::from([10, 20]));
    assert!(h[&10] > 1500 && h[&20] > 1500, "high temperature should mix the two kept tokens: {h:?}");
}

#[test]
fn min_p_truncates_relative_to_max() {
    let mut logits = vec![f32::NEG_INFINITY; V];
    logits[1] = 0.0; // p ~ 0.5
    logits[2] = (0.3f32 / 0.5).ln(); // p ~ 0.3
    logits[3] = (0.2f32 / 0.5).ln(); // p ~ 0.2
    let mut p = base(1.0);
    p.min_p = 0.5; // keep p >= 0.25
    let h = histogram(&logits, &p, 4000, 3);
    assert!(h.contains_key(&1) && h.contains_key(&2));
    assert!(!h.contains_key(&3), "token below min_p * p_max must never be sampled: {h:?}");
}

#[test]
fn top_n_sigma_masks_tail_pre_softmax() {
    let mut logits = vec![0.0f32; V];
    logits[7] = 12.0;
    logits[8] = 11.5;
    let mut p = base(10.0); // very flat softmax without the sigma cut
    p.top_n_sigma = 1.0;
    let h = histogram(&logits, &p, 3000, 11);
    assert_eq!(h.keys().copied().collect::<HashSet<_>>(), HashSet::from([7, 8]), "{h:?}");
    p.top_n_sigma = -1.0;
    let h2 = histogram(&logits, &p, 3000, 11);
    assert!(h2.len() > 10, "without top-n-sigma the high temperature spreads mass");
}

#[test]
fn adaptive_p_steers_towards_target_and_tracks_ema() {
    let mut logits = vec![f32::NEG_INFINITY; V];
    logits[1] = (0.9f32).ln();
    logits[2] = (0.1f32).ln();
    let mut p = base(1.0);
    p.adaptive_target = 0.1;
    p.adaptive_decay = 0.5;
    let h = histogram(&logits, &p, 6000, 5);
    // weights exp(-4|p - 0.1|): 0.9 -> 0.9 * e^-3.2 = 0.0367, 0.1 -> 0.1 => token 2 ~ 73%.
    let frac2 = h[&2] as f64 / 6000.0;
    assert!((frac2 - 0.7316).abs() < 0.04, "adaptive-p share {frac2}");

    let mut st = SamplingState::new(false, None);
    let mut rng = SmallRng::seed_from_u64(9);
    let t = sample(&logits, &p, &mut st, None, &mut rng);
    assert!(st.adaptive_initialized);
    let p_orig = if t == 1 { 0.9 } else { 0.1 };
    assert!((st.adaptive_ema - p_orig).abs() < 1e-4);
    let prev = st.adaptive_ema;
    let t2 = sample(&logits, &p, &mut st, None, &mut rng);
    let p2 = if t2 == 1 { 0.9 } else { 0.1 };
    assert!((st.adaptive_ema - (0.5 * prev + 0.5 * p2)).abs() < 1e-4);
}

#[test]
fn thinking_budget_forces_think_end() {
    let mut logits = vec![0.0f32; V];
    logits[5] = 10.0;
    let mut p = base(0.0);
    p.thinking_budget = 3;
    let mut st = SamplingState::new(true, None);
    let mut rng = SmallRng::seed_from_u64(0);
    for _ in 0..3 {
        assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 5);
    }
    assert_eq!(st.think_tokens, 3);
    let t = sample(&logits, &p, &mut st, None, &mut rng);
    assert_eq!(t, THINK_END);
    assert!(st.thinking_budget_forced);
    assert!(!st.in_think);
    // After </think> the budget no longer applies.
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 5);
}

#[test]
fn phase_aware_code_temperature_split() {
    // Near-uniform logits with a slight max at token 9.
    let mut logits: Vec<f32> = (0..V).map(|i| (i as f32 * 0.37).sin() * 0.05).collect();
    logits[9] = 0.2;
    let mut p = base(1.5);
    p.code_temperature = Some(0.0); // code/tool phase becomes greedy
    let mut rng = SmallRng::seed_from_u64(42);
    // Inside <think>: exploration temperature -> diverse samples.
    let mut seen = HashSet::new();
    for _ in 0..200 {
        let mut st = SamplingState::new(true, None);
        seen.insert(sample(&logits, &p, &mut st, None, &mut rng));
    }
    assert!(seen.len() > 10, "think phase must use the exploration temperature");
    // After </think>: code temperature -> crisp argmax.
    for _ in 0..50 {
        let mut st = SamplingState::new(false, None);
        assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 9);
    }
    // Inside a tool call (even while in_think) the code temperature applies too.
    let mut st = SamplingState::new(true, None);
    st.in_tool_call = true;
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 9);
    // Phase tracking follows the special tokens.
    let mut st = SamplingState::new(false, None);
    st.advance(THINK_START, &specials());
    assert!(st.in_think);
    st.advance(TOOL_START, &specials());
    assert!(st.in_tool_call);
    st.advance(TOOL_END, &specials());
    assert!(!st.in_tool_call);
}

#[test]
fn no_tools_blocks_tool_call_token() {
    let mut logits = vec![0.0f32; V];
    logits[TOOL_START as usize] = 50.0;
    logits[3] = 1.0;
    let mut p = base(0.0);
    p.has_tools = false;
    let mut rng = SmallRng::seed_from_u64(0);
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 3);
    // With tools declared the token stays available.
    p.has_tools = true;
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), TOOL_START);
    // block_tools_when_none=false disables the guard.
    p.has_tools = false;
    p.block_tools_when_none = false;
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), TOOL_START);
}

#[test]
fn presence_frequency_repetition_penalties() {
    let mut logits = vec![0.0f32; V];
    logits[4] = 1.0;
    logits[6] = 0.9;
    let mut p = base(0.0);
    p.presence_penalty = 0.15;
    let mut rng = SmallRng::seed_from_u64(0);
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, Some(&[4]), &mut rng), 6, "presence penalty demotes a seen token");
    // First token after prefill (recent=None) is never penalised.
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, None, &mut rng), 4);
    let mut p = base(0.0);
    p.repetition_penalty = 1.2; // 1.0 / 1.2 = 0.833 < 0.9
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, Some(&[4]), &mut rng), 6);
    let mut p = base(0.0);
    p.frequency_penalty = 0.04; // 1.0 - 3 * 0.04 = 0.88 < 0.9
    let mut st = SamplingState::new(false, None);
    assert_eq!(sample(&logits, &p, &mut st, Some(&[4, 4, 4]), &mut rng), 6);
}

#[test]
fn top_p_nucleus_cut() {
    let mut logits = vec![f32::NEG_INFINITY; V];
    for (i, pr) in [(1usize, 0.5f32), (2, 0.3), (3, 0.15), (4, 0.05)] {
        logits[i] = pr.ln();
    }
    let mut p = base(1.0);
    p.top_p = 0.7; // keeps 1 (cdf_prev 0) and 2 (cdf_prev 0.5); drops 3 (0.8 > 0.7)
    let h = histogram(&logits, &p, 4000, 21);
    assert_eq!(h.keys().copied().collect::<HashSet<_>>(), HashSet::from([1, 2]));
    p.top_k = 3; // same cut through the top-k path
    let h = histogram(&logits, &p, 4000, 22);
    assert_eq!(h.keys().copied().collect::<HashSet<_>>(), HashSet::from([1, 2]));
}

#[test]
fn env_defaults_match_python() {
    let g = common::golden();
    let empty: [(&str, &str); 0] = [];
    for c in g["env_cases"].as_array().unwrap() {
        let kw = &c["kwargs"];
        let o = SamplingOverrides {
            temperature: kw.get("temperature").and_then(|v| v.as_f64()).map(|v| v as f32),
            top_k: kw.get("top_k").and_then(|v| v.as_i64()),
            code_temperature: kw.get("code_temperature").and_then(|v| v.as_f64()).map(|v| v as f32),
            thinking_budget: kw.get("thinking_budget").and_then(|v| v.as_u64()).map(|v| v as usize),
            strict_tools: kw.get("strict_tools").and_then(|v| v.as_bool()),
            ..Default::default()
        };
        let sp = SamplingParams::from_env_defaults(&o, &empty);
        let w = &c["params"];
        let f = |k: &str| w[k].as_f64().unwrap() as f32;
        assert_eq!(sp.temperature, f("temperature"));
        assert_eq!(sp.code_temperature, w["code_temperature"].as_f64().map(|v| v as f32), "{kw}");
        assert_eq!(sp.top_p, f("top_p"));
        assert_eq!(sp.top_k, w["top_k"].as_i64().unwrap());
        assert_eq!(sp.min_p, f("min_p"));
        assert_eq!(sp.top_n_sigma, f("top_n_sigma"));
        assert_eq!(sp.presence_penalty, f("presence_penalty"));
        assert_eq!(sp.repetition_penalty, f("repetition_penalty"));
        assert_eq!(sp.dry_multiplier, f("dry_multiplier"));
        assert_eq!(sp.dry_allowed_length, w["dry_allowed_length"].as_u64().unwrap() as usize);
        assert_eq!(sp.dry_penalty_last_n, w["dry_penalty_last_n"].as_u64().unwrap() as usize);
        assert_eq!(sp.thinking_budget, w["thinking_budget"].as_u64().unwrap() as usize);
        assert_eq!(sp.strict_tools, w["strict_tools"].as_bool().unwrap());
    }
    // Env overrides are honoured.
    let env = [("WARP_DEFAULT_TOP_K", "40"), ("WARP_DEFAULT_CODE_TEMP", "off"), ("WARP_STRICT_TOOLS", "no")];
    let sp = SamplingParams::from_env_defaults(&SamplingOverrides { temperature: Some(0.7), ..Default::default() }, &env);
    assert_eq!(sp.top_k, 40);
    assert_eq!(sp.code_temperature, None);
    assert!(!sp.strict_tools);
}

#[test]
fn special_token_ids_match_python() {
    let g = common::golden();
    let Some(tok) = common::tokenizer() else { eprintln!("skipping: set WARPD_BUNDLE_DIR"); return; };
    let sp = SpecialTokenIds::from_tokenizer(tok);
    let w = &g["specials"];
    assert_eq!(sp.think_start, w["think_start"].as_u64().map(|v| v as u32));
    assert_eq!(sp.think_end, w["think_end"].as_u64().map(|v| v as u32));
    assert_eq!(sp.tool_call_start, w["tool_call_start"].as_u64().map(|v| v as u32));
    assert_eq!(sp.tool_call_end, w["tool_call_end"].as_u64().map(|v| v as u32));
    assert_eq!(sp.im_end, w["im_end"].as_u64().map(|v| v as u32));
    let want: HashSet<u32> = w["dry_breakers"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(sp.dry_breakers, want);
}
