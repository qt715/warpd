//! Full decode-step sampling pipeline — exact port of `warp_engine.sampling.sample_next_token`.
//!
//! Order: thinking budget -> lazy tool grammar (+jump-forward) -> no-tools `<tool_call>` block ->
//! phase-aware temperature/min_p -> presence/frequency/repetition + DRY -> greedy | top-n-sigma ->
//! top-k -> softmax(T) -> min-p -> top-p -> adaptive-p -> multinomial.
//! All buffers live in [`SamplerScratch`] and are reused across steps (no per-token allocation).

use super::dry::{DryConfig, compute_dry_penalties};
use super::grammar::MaskOutcome;
use super::params::{SamplingParams, SamplingState, SpecialTokenIds};
use half::bf16;
use rand::Rng;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Maximum `K` supported by the GPU `warpd_gpu_topk_bf16` kernel.
pub const MAX_GPU_TOPK: usize = 128;

/// Reusable per-worker buffers sized to the vocabulary (plus small reusable buffers for GPU top-K).
pub struct SamplerScratch {
    pub logits: Vec<f32>,
    vocab_size: usize,
    probs: Vec<f32>,
    orig_probs: Vec<f32>,
    cand: Vec<u32>,
    counts: Vec<(u32, u32)>,
    dry_scratch: Vec<(u32, usize)>,
    dry_out: Vec<(u32, f32)>,
    heap: BinaryHeap<HeapItem>,
    tmp: Vec<f32>,
    topk_pairs: Vec<(f32, u32)>,
}

#[derive(Clone, Copy)]
struct HeapItem {
    val: f32,
    idx: u32,
}

// Min-heap ordering on (value, then larger index first) so the heap root is the weakest of the kept top-k.
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse: smaller value = "greater" priority (root); ties: larger index is weaker.
        other.val.total_cmp(&self.val).then_with(|| self.idx.cmp(&other.idx))
    }
}

impl SamplerScratch {
    pub fn new(vocab: usize) -> Self {
        Self {
            logits: vec![0.0; vocab],
            vocab_size: vocab,
            probs: Vec::with_capacity(vocab),
            orig_probs: Vec::with_capacity(vocab),
            cand: Vec::with_capacity(vocab),
            counts: Vec::with_capacity(512),
            dry_scratch: Vec::with_capacity(64),
            dry_out: Vec::with_capacity(64),
            heap: BinaryHeap::with_capacity(64),
            tmp: Vec::with_capacity(vocab),
            topk_pairs: Vec::with_capacity(MAX_GPU_TOPK),
        }
    }

    /// Lightweight scratch sized for GPU top-K sampling (avoids allocating full-vocab CPU buffers
    /// unless `load_bf16` / `load_f32` is later called).
    pub fn new_topk(vocab: usize, max_k: usize) -> Self {
        let cap = max_k.max(MAX_GPU_TOPK);
        Self {
            logits: Vec::new(),
            vocab_size: vocab,
            probs: Vec::with_capacity(cap),
            orig_probs: Vec::with_capacity(cap),
            cand: Vec::with_capacity(cap),
            counts: Vec::with_capacity(256),
            dry_scratch: Vec::with_capacity(64),
            dry_out: Vec::with_capacity(64),
            heap: BinaryHeap::with_capacity(64),
            tmp: Vec::new(),
            topk_pairs: Vec::with_capacity(cap),
        }
    }

    /// Load BF16 logits (bit patterns) into the f32 work buffer.
    pub fn load_bf16(&mut self, logits: &[u16]) {
        self.vocab_size = logits.len();
        self.logits.resize(logits.len(), 0.0);
        for (d, &s) in self.logits.iter_mut().zip(logits) {
            *d = bf16::from_bits(s).to_f32();
        }
    }

    pub fn load_f32(&mut self, logits: &[f32]) {
        self.vocab_size = logits.len();
        self.logits.clear();
        self.logits.extend_from_slice(logits);
    }
}

/// Phase-aware effective `(temperature, min_p)`.
#[inline]
fn effective_temp_and_min_p(params: &SamplingParams, state: &SamplingState) -> (f32, f32) {
    let mut eff_temp = params.temperature;
    let mut eff_min_p = params.min_p;
    if let Some(ct) = params.code_temperature
        && (!state.in_think || state.in_tool_call)
        && eff_temp > 0.0
    {
        eff_temp = ct;
        if eff_min_p <= 0.0 {
            eff_min_p = 0.03;
        }
    }
    (eff_temp, eff_min_p)
}

/// True when this decode step is pure greedy with no active CPU-side penalties, so the GPU
/// `warpd_gpu_argmax_bf16` fast path (4 bytes D2H per row) is exact.
/// Callers still check thinking budget, grammar `BitmaskOutcome`, and the no-tools guard.
#[inline]
pub fn can_use_gpu_argmax(params: &SamplingParams, state: &SamplingState, recent: Option<&[u32]>) -> bool {
    let (eff_temp, _) = effective_temp_and_min_p(params, state);
    if eff_temp > 0.0 {
        return false;
    }
    let has_recent = recent.is_some_and(|r| !r.is_empty());
    let need_tok_pen = params.repetition_penalty != 1.0 || params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;
    !(has_recent && need_tok_pen)
}

/// Recommended `K` (`1..=128`) for `warpd_gpu_topk_bf16` + [`sample_from_topk_candidates`], or
/// `None` if the request requires full-vocab CPU fallback (`top_k > 128` or `capture_topk > 128`).
#[inline]
pub fn recommended_gpu_topk(
    params: &SamplingParams,
    state: &SamplingState,
    recent: Option<&[u32]>,
    capture_topk: usize,
) -> Option<usize> {
    if capture_topk > MAX_GPU_TOPK || params.top_k > MAX_GPU_TOPK as i64 {
        return None;
    }
    let (eff_temp, _) = effective_temp_and_min_p(params, state);
    let has_recent = recent.is_some_and(|r| !r.is_empty());
    let has_penalties = has_recent
        && (params.repetition_penalty != 1.0
            || params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0
            || (eff_temp > 0.0 && params.dry_multiplier > 0.0 && !state.in_tool_call));
    let block_tool_pad = usize::from(!params.has_tools && params.block_tools_when_none);

    let k = if eff_temp <= 0.0 {
        if has_penalties { 64 } else { 1 + block_tool_pad }
    } else if params.top_k > 0 {
        let base = params.top_k as usize;
        if has_penalties { (base + 44).min(MAX_GPU_TOPK) } else { (base + block_tool_pad).min(MAX_GPU_TOPK) }
    } else {
        MAX_GPU_TOPK
    };
    Some(k.max(capture_topk).clamp(1, MAX_GPU_TOPK))
}

/// First index of the maximum (PyTorch `argmax` tie behaviour).
#[inline]
fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Indices of the `k` largest values, sorted descending (ties: lower index first).
fn top_k_indices(v: &[f32], k: usize, heap: &mut BinaryHeap<HeapItem>, out: &mut Vec<u32>) {
    out.clear();
    heap.clear();
    if k <= 256 {
        for (i, &x) in v.iter().enumerate() {
            let it = HeapItem { val: x, idx: i as u32 };
            if heap.len() < k {
                heap.push(it);
            } else if let Some(mut root) = heap.peek_mut() {
                // root is the weakest kept element; replace when strictly better.
                if x > root.val {
                    *root = it;
                }
            }
        }
        out.extend(heap.drain().map(|h| h.idx));
    } else {
        out.extend(0..v.len() as u32);
        out.select_nth_unstable_by(k - 1, |&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
        out.truncate(k);
    }
    out.sort_unstable_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
}

fn softmax_into(vals: impl Iterator<Item = f32>, inv_t: f32, out: &mut Vec<f32>) {
    out.clear();
    out.extend(vals.map(|x| x * inv_t));
    let mx = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if mx == f32::NEG_INFINITY {
        out.iter_mut().for_each(|x| *x = f32::NAN);
        return;
    }
    let mut s = 0.0f32;
    for x in out.iter_mut() {
        *x = (*x - mx).exp();
        s += *x;
    }
    for x in out.iter_mut() {
        *x /= s;
    }
}

/// Run the decode-step sampling pipeline over `K` pre-extracted top-K GPU candidates
/// (`cand_vals[i]` = FP32 logit of token `cand_ids[i]`; negative IDs are ignored as padding).
///
/// Grammar bitmasking (if active) and `top_n_sigma` (if `params.top_n_sigma > 0`) are expected
/// to have already been applied on the GPU via `warpd_gpu_apply_bitmask_bf16` /
/// `warpd_gpu_topk_bf16`. Runs thinking budget, no-tools `<tool_call>` guard, phase-aware
/// temperature/min_p, DRY + presence/frequency/repetition penalties, greedy, top-k, softmax(T),
/// min-p, top-p, adaptive-p, and multinomial sampling in <5 microseconds over `<= 128` floats
/// with zero heap allocations once `scratch` is warm.
pub fn sample_from_topk_candidates<R: Rng + ?Sized>(
    cand_vals: &[f32],
    cand_ids: &[i32],
    scratch: &mut SamplerScratch,
    params: &SamplingParams,
    state: &mut SamplingState,
    specials: &SpecialTokenIds,
    recent: Option<&[u32]>,
    rng: &mut R,
) -> u32 {
    // 1. Hard thinking budget.
    let vocab = scratch.vocab_size;
    if params.thinking_budget > 0
        && state.in_think
        && state.think_tokens >= params.thinking_budget
        && let Some(te) = specials.think_end.filter(|&t| (t as usize) < vocab)
    {
        state.thinking_budget_forced = true;
        state.advance(te, specials);
        return te;
    }

    // 2. Ingest valid GPU candidates (ignore negative padding slots).
    scratch.topk_pairs.clear();
    for (&val, &id) in cand_vals.iter().zip(cand_ids.iter()) {
        if id >= 0 {
            scratch.topk_pairs.push((val, id as u32));
        }
    }
    if scratch.topk_pairs.is_empty() {
        state.advance(0, specials);
        return 0;
    }

    // 3. No-tools safety guard.
    if !params.has_tools
        && params.block_tools_when_none
        && let Some(t) = specials.tool_call_start
    {
        for (val, id) in scratch.topk_pairs.iter_mut() {
            if *id == t {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    // 4. Phase-aware temperature / min_p.
    let (eff_temp, eff_min_p) = effective_temp_and_min_p(params, state);

    // 5. DRY + presence/frequency/repetition penalties (zero heap alloc for K <= 128).
    if let Some(recent) = recent.filter(|r| !r.is_empty()) {
        // Skip DRY inside <tool_call> payloads: DRY penalizes repeated float arrays / code syntax into stray newlines; hit_periodic_loop still catches runaway loops.
        if eff_temp > 0.0 && params.dry_multiplier > 0.0 && !state.in_tool_call {
            let cfg = DryConfig {
                multiplier: params.dry_multiplier,
                base: params.dry_base,
                allowed_length: params.dry_allowed_length,
                penalty_last_n: params.dry_penalty_last_n,
            };
            compute_dry_penalties(recent, &cfg, &specials.dry_breakers, &mut scratch.dry_scratch, &mut scratch.dry_out);
        } else {
            scratch.dry_out.clear();
        }
        let need_tok_pen = params.repetition_penalty != 1.0 || params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;
        let has_dry = !scratch.dry_out.is_empty();
        if has_dry {
            state.dry_penalized_steps += 1;
        }
        if need_tok_pen || has_dry {
            let m = scratch.topk_pairs.len();
            if m <= MAX_GPU_TOPK {
                // 256-slot stack open-addressed map (load <= 0.5, EMPTY = u32::MAX never collides with i32 >= 0).
                const EMPTY: u32 = u32::MAX;
                let mut keys = [EMPTY; 256];
                let mut slots = [0u8; 256];
                for (ci, &(_, id)) in scratch.topk_pairs.iter().enumerate() {
                    let mut h = (id.wrapping_mul(0x9E37_79B9) >> 24) as usize;
                    while keys[h] != EMPTY && keys[h] != id {
                        h = (h + 1) & 255;
                    }
                    keys[h] = id;
                    slots[h] = ci as u8;
                }
                let lookup = |tok: u32| -> Option<usize> {
                    let mut h = (tok.wrapping_mul(0x9E37_79B9) >> 24) as usize;
                    while keys[h] != EMPTY {
                        if keys[h] == tok {
                            return Some(slots[h] as usize);
                        }
                        h = (h + 1) & 255;
                    }
                    None
                };

                if need_tok_pen {
                    let mut cand_counts = [0u32; MAX_GPU_TOPK];
                    let tail = if recent.len() > params.penalty_window {
                        &recent[recent.len() - params.penalty_window..]
                    } else {
                        recent
                    };
                    for &t in tail {
                        if let Some(ci) = lookup(t) {
                            cand_counts[ci] += 1;
                        }
                    }
                    for (ci, (val, _)) in scratch.topk_pairs.iter_mut().enumerate() {
                        let c = cand_counts[ci];
                        if c > 0 {
                            let mut v = *val;
                            if params.presence_penalty != 0.0 {
                                v -= params.presence_penalty;
                            }
                            if params.frequency_penalty != 0.0 {
                                v -= params.frequency_penalty * c as f32;
                            }
                            if params.repetition_penalty != 1.0 {
                                v = if v > 0.0 { v / params.repetition_penalty } else { v * params.repetition_penalty };
                            }
                            *val = v;
                        }
                    }
                }
                if has_dry {
                    for &(t, pen) in scratch.dry_out.iter() {
                        if let Some(ci) = lookup(t) {
                            scratch.topk_pairs[ci].0 -= pen;
                        }
                    }
                }
            } else {
                // Fallback for callers supplying > 128 candidates.
                if need_tok_pen {
                    let tail = if recent.len() > params.penalty_window {
                        &recent[recent.len() - params.penalty_window..]
                    } else {
                        recent
                    };
                    scratch.counts.clear();
                    for &t in tail {
                        match scratch.counts.iter_mut().find(|(c, _)| *c == t) {
                            Some(e) => e.1 += 1,
                            None => scratch.counts.push((t, 1)),
                        }
                    }
                    for &(t, c) in scratch.counts.iter() {
                        if let Some((val, _)) = scratch.topk_pairs.iter_mut().find(|(_, id)| *id == t) {
                            let mut v = *val;
                            if params.presence_penalty != 0.0 {
                                v -= params.presence_penalty;
                            }
                            if params.frequency_penalty != 0.0 {
                                v -= params.frequency_penalty * c as f32;
                            }
                            if params.repetition_penalty != 1.0 {
                                v = if v > 0.0 { v / params.repetition_penalty } else { v * params.repetition_penalty };
                            }
                            *val = v;
                        }
                    }
                }
                if has_dry {
                    for &(t, pen) in scratch.dry_out.iter() {
                        if let Some((val, _)) = scratch.topk_pairs.iter_mut().find(|(_, id)| *id == t) {
                            *val -= pen;
                        }
                    }
                }
            }
        }
    }

    // 6. Greedy (exact smaller-index tie breaking).
    if eff_temp <= 0.0 {
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = scratch.topk_pairs[0].1;
        let mut found = false;
        for &(val, id) in scratch.topk_pairs.iter() {
            if val > best_val || (val == best_val && (!found || id < best_id)) {
                best_val = val;
                best_id = id;
                found = true;
            }
        }
        state.advance(best_id, specials);
        return best_id;
    }

    // 7. Re-sort descending after penalties/guard (ties: smaller token id first).
    scratch.topk_pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // 8. Top-k truncation + softmax(T).
    let inv_t = 1.0 / eff_temp;
    let k_use = params.top_k;
    if k_use > 0 && (k_use as usize) < scratch.topk_pairs.len() {
        scratch.topk_pairs.truncate(k_use as usize);
    }
    softmax_into(scratch.topk_pairs.iter().map(|&(v, _)| v), inv_t, &mut scratch.probs);
    scratch.orig_probs.clear();
    scratch.orig_probs.extend_from_slice(&scratch.probs);

    // 9. Min-p.
    if eff_min_p > 0.0 {
        let p_max = scratch.probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let thr = eff_min_p * p_max;
        if scratch.probs.iter().any(|&p| p >= thr) {
            for p in scratch.probs.iter_mut() {
                if p.is_nan() || *p < thr {
                    *p = 0.0;
                }
            }
        }
    }

    // 10. Top-p (nucleus) — already sorted descending by (logit, -id).
    if params.top_p < 1.0 {
        let mut cdf = 0.0f32;
        for p in scratch.probs.iter_mut() {
            cdf += *p;
            if cdf - *p > params.top_p {
                *p = 0.0;
            }
        }
    }

    // 11. Adaptive-p.
    let adaptive = params.adaptive_target > 0.0 && params.adaptive_target < 1.0;
    if adaptive {
        let tgt = params.adaptive_target;
        let ema = if state.adaptive_initialized { state.adaptive_ema } else { tgt };
        let adj = (2.0 * tgt - ema).clamp(0.01, 0.99);
        if scratch.probs.iter().any(|&p| p > 0.0) {
            for p in scratch.probs.iter_mut() {
                let w = if *p > 0.0 { (-4.0 * (*p - adj).abs()).exp() } else { 0.0 };
                *p *= w;
            }
        }
    }

    // 12. Multinomial.
    let s: f32 = scratch.probs.iter().sum();
    let tid = if !s.is_finite() || s <= 1e-12 {
        scratch.topk_pairs[0].1
    } else {
        let r: f32 = rng.random::<f32>() * s;
        let mut acc = 0.0f32;
        let mut pick = None;
        let mut last_nz = 0usize;
        for (i, &p) in scratch.probs.iter().enumerate() {
            if p > 0.0 {
                last_nz = i;
                acc += p;
                if r < acc {
                    pick = Some(i);
                    break;
                }
            }
        }
        let pick = pick.unwrap_or(last_nz);
        let tid = scratch.topk_pairs[pick].1;
        if adaptive {
            let p_orig = scratch.orig_probs[pick];
            if !state.adaptive_initialized {
                state.adaptive_ema = p_orig;
                state.adaptive_initialized = true;
            } else {
                let d = params.adaptive_decay;
                state.adaptive_ema = d * state.adaptive_ema + (1.0 - d) * p_orig;
            }
        }
        tid
    };
    state.advance(tid, specials);
    tid
}

/// Run the full pipeline on `scratch.logits` (already loaded) and return the sampled token.
pub fn sample_next_token<R: Rng + ?Sized>(
    scratch: &mut SamplerScratch,
    params: &SamplingParams,
    state: &mut SamplingState,
    specials: &SpecialTokenIds,
    recent: Option<&[u32]>,
    rng: &mut R,
) -> u32 {
    let v = scratch.logits.len();

    // 1. Hard thinking budget.
    if params.thinking_budget > 0
        && state.in_think
        && state.think_tokens >= params.thinking_budget
        && let Some(te) = specials.think_end.filter(|&t| (t as usize) < v)
    {
        state.thinking_budget_forced = true;
        state.advance(te, specials);
        return te;
    }

    // 2. Lazy tool-call constraint + single-token jump-forward.
    if let Some(m) = state.tool_matcher.as_mut()
        && m.active
        && let MaskOutcome::Forced(t) = m.apply(&mut scratch.logits, specials.tool_call_end)
    {
        state.advance(t, specials);
        return t;
    }

    // 3. No-tools safety guard.
    if !params.has_tools
        && params.block_tools_when_none
        && let Some(t) = specials.tool_call_start.filter(|&t| (t as usize) < v)
    {
        scratch.logits[t as usize] = f32::NEG_INFINITY;
    }

    // 4. Phase-aware temperature / min_p.
    let (eff_temp, eff_min_p) = effective_temp_and_min_p(params, state);

    // 5. DRY + presence/frequency/repetition penalties.
    if let Some(recent) = recent.filter(|r| !r.is_empty()) {
        // Skip DRY inside <tool_call> payloads (matches top-k fast path).
        if eff_temp > 0.0 && params.dry_multiplier > 0.0 && !state.in_tool_call {
            let cfg = DryConfig {
                multiplier: params.dry_multiplier,
                base: params.dry_base,
                allowed_length: params.dry_allowed_length,
                penalty_last_n: params.dry_penalty_last_n,
            };
            compute_dry_penalties(recent, &cfg, &specials.dry_breakers, &mut scratch.dry_scratch, &mut scratch.dry_out);
        } else {
            scratch.dry_out.clear();
        }
        let need_tok_pen = params.repetition_penalty != 1.0 || params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;
        if need_tok_pen {
            let tail = if recent.len() > params.penalty_window { &recent[recent.len() - params.penalty_window..] } else { recent };
            scratch.counts.clear();
            for &t in tail {
                if (t as usize) < v {
                    match scratch.counts.iter_mut().find(|(c, _)| *c == t) {
                        Some(e) => e.1 += 1,
                        None => scratch.counts.push((t, 1)),
                    }
                }
            }
            for &(t, c) in scratch.counts.iter() {
                let mut val = scratch.logits[t as usize];
                if params.presence_penalty != 0.0 {
                    val -= params.presence_penalty;
                }
                if params.frequency_penalty != 0.0 {
                    val -= params.frequency_penalty * c as f32;
                }
                if params.repetition_penalty != 1.0 {
                    val = if val > 0.0 { val / params.repetition_penalty } else { val * params.repetition_penalty };
                }
                scratch.logits[t as usize] = val;
            }
        }
        if !scratch.dry_out.is_empty() {
            state.dry_penalized_steps += 1;
            for &(t, pen) in scratch.dry_out.iter() {
                if (t as usize) < v {
                    scratch.logits[t as usize] -= pen;
                }
            }
        }
    }

    // 6. Greedy.
    if eff_temp <= 0.0 {
        let tid = argmax(&scratch.logits) as u32;
        state.advance(tid, specials);
        return tid;
    }

    // 7. Pre-softmax top-n-sigma over finite logits.
    if params.top_n_sigma > 0.0 {
        let (mut n, mut sum, mut mx) = (0usize, 0.0f64, f32::NEG_INFINITY);
        for &x in scratch.logits.iter() {
            if x.is_finite() {
                n += 1;
                sum += x as f64;
                mx = mx.max(x);
            }
        }
        if n > 0 {
            let mean = sum / n as f64;
            let var = scratch.logits.iter().filter(|x| x.is_finite()).map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let std = var.sqrt() as f32;
            if std > 1e-6 {
                let thresh = mx - params.top_n_sigma * std;
                for x in scratch.logits.iter_mut() {
                    if *x < thresh {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    // 8. Top-k pre-filter + softmax(T).
    let inv_t = 1.0 / eff_temp;
    let k_use = params.top_k;
    let mut cand_is_vocab = true;
    if k_use > 0 && (k_use as usize) < v {
        top_k_indices(&scratch.logits, k_use as usize, &mut scratch.heap, &mut scratch.cand);
        let lg = &scratch.logits;
        softmax_into(scratch.cand.iter().map(|&i| lg[i as usize]), inv_t, &mut scratch.probs);
        cand_is_vocab = false;
    } else {
        softmax_into(scratch.logits.iter().copied(), inv_t, &mut scratch.probs);
        scratch.cand.clear();
    }
    scratch.orig_probs.clear();
    scratch.orig_probs.extend_from_slice(&scratch.probs);

    // 9. Min-p.
    if eff_min_p > 0.0 {
        let p_max = scratch.probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let thr = eff_min_p * p_max;
        if scratch.probs.iter().any(|&p| p >= thr) {
            for p in scratch.probs.iter_mut() {
                if p.is_nan() || *p < thr {
                    *p = 0.0;
                }
            }
        }
    }

    // 10. Top-p (nucleus).
    if params.top_p < 1.0 {
        if cand_is_vocab {
            scratch.cand.clear();
            scratch.cand.extend(0..v as u32);
            let probs = &scratch.probs;
            scratch.cand.sort_unstable_by(|&a, &b| probs[b as usize].total_cmp(&probs[a as usize]).then(a.cmp(&b)));
            scratch.tmp.clear();
            scratch.tmp.extend(scratch.cand.iter().map(|&i| scratch.probs[i as usize]));
            std::mem::swap(&mut scratch.probs, &mut scratch.tmp);
            scratch.tmp.clear();
            scratch.tmp.extend(scratch.cand.iter().map(|&i| scratch.orig_probs[i as usize]));
            std::mem::swap(&mut scratch.orig_probs, &mut scratch.tmp);
            cand_is_vocab = false;
        }
        let mut cdf = 0.0f32;
        for p in scratch.probs.iter_mut() {
            cdf += *p;
            if cdf - *p > params.top_p {
                *p = 0.0;
            }
        }
    }

    // 11. Adaptive-p.
    let adaptive = params.adaptive_target > 0.0 && params.adaptive_target < 1.0;
    if adaptive {
        let tgt = params.adaptive_target;
        let ema = if state.adaptive_initialized { state.adaptive_ema } else { tgt };
        let adj = (2.0 * tgt - ema).clamp(0.01, 0.99);
        if scratch.probs.iter().any(|&p| p > 0.0) {
            for p in scratch.probs.iter_mut() {
                let w = if *p > 0.0 { (-4.0 * (*p - adj).abs()).exp() } else { 0.0 };
                *p *= w;
            }
        }
    }

    // 12. Multinomial.
    let s: f32 = scratch.probs.iter().sum();
    let tid = if !s.is_finite() || s <= 1e-12 {
        argmax(&scratch.logits) as u32
    } else {
        let r: f32 = rng.random::<f32>() * s;
        let mut acc = 0.0f32;
        let mut pick = None;
        let mut last_nz = 0usize;
        for (i, &p) in scratch.probs.iter().enumerate() {
            if p > 0.0 {
                last_nz = i;
                acc += p;
                if r < acc {
                    pick = Some(i);
                    break;
                }
            }
        }
        let pick = pick.unwrap_or(last_nz);
        let tid = if cand_is_vocab { pick as u32 } else { scratch.cand[pick] };
        if adaptive {
            let p_orig = scratch.orig_probs[pick];
            if !state.adaptive_initialized {
                state.adaptive_ema = p_orig;
                state.adaptive_initialized = true;
            } else {
                let d = params.adaptive_decay;
                state.adaptive_ema = d * state.adaptive_ema + (1.0 - d) * p_orig;
            }
        }
        tid
    };
    state.advance(tid, specials);
    tid
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use std::collections::HashSet;

    fn test_specials() -> SpecialTokenIds {
        SpecialTokenIds {
            think_start: Some(200),
            think_end: Some(201),
            tool_call_start: Some(202),
            tool_call_end: Some(203),
            im_end: Some(204),
            dry_breakers: HashSet::from([200, 201, 202, 203, 210]),
        }
    }

    fn plain_params(temp: f32) -> SamplingParams {
        SamplingParams {
            temperature: temp,
            code_temperature: None,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            top_n_sigma: -1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_window: 256,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 1024,
            thinking_budget: 0,
            strict_tools: true,
            block_tools_when_none: false,
            has_tools: false,
        }
    }

    /// Reference GPU `warpd_gpu_topk_bf16` extraction (exact bf16 tie-break + optional top-n-sigma).
    fn simulate_gpu_topk(logits: &[f32], k: usize, top_n_sigma: f32) -> (Vec<f32>, Vec<i32>) {
        let mut pairs: Vec<(f32, i32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as i32)).collect();
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        pairs.truncate(k);
        if top_n_sigma > 0.0 {
            let (mut n, mut sum, mut mx) = (0usize, 0.0f64, f32::NEG_INFINITY);
            for &x in logits {
                if x.is_finite() {
                    n += 1;
                    sum += x as f64;
                    mx = mx.max(x);
                }
            }
            if n > 0 {
                let mean = sum / n as f64;
                let var = logits.iter().filter(|x| x.is_finite()).map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;
                let std = var.sqrt() as f32;
                if std > 1e-6 {
                    let thresh = mx - top_n_sigma * std;
                    for (v, _) in pairs.iter_mut() {
                        if *v < thresh {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
        while pairs.len() < k {
            pairs.push((f32::NEG_INFINITY, -1));
        }
        let vals = pairs.iter().map(|&(v, _)| v).collect();
        let ids = pairs.iter().map(|&(_, id)| id).collect();
        (vals, ids)
    }

    fn make_synthetic_logits(v: usize) -> Vec<f32> {
        (0..v)
            .map(|i| {
                // Realistic peaked distribution with a few high candidates and long tail, quantized to bf16.
                let base = -6.0 + ((i.wrapping_mul(37) % 100) as f32) * 0.05;
                let peak = match i {
                    17 => 11.5,
                    42 => 11.0,
                    5 => 10.75,
                    99 => 10.25,
                    123 => 9.5,
                    7 => 9.25,
                    202 => 12.0, // tool_call_start
                    _ => base,
                };
                bf16::from_f32(peak).to_f32()
            })
            .collect()
    }

    #[test]
    fn topk_greedy_matches_full_vocab_including_ties_and_no_tools_guard() {
        let sp = test_specials();
        // 1. Tie-breaking: smaller index must win.
        let mut logits = vec![-2.0f32; 256];
        logits[88] = 5.0;
        logits[12] = 5.0;
        logits[150] = 5.0;
        let p = plain_params(0.0);
        let (vals, ids) = simulate_gpu_topk(&logits, 32, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 32);
        sc_full.load_f32(&logits);
        let mut st_full = SamplingState::new(false, None);
        let mut st_topk = SamplingState::new(false, None);
        let t_full = sample_next_token(&mut sc_full, &p, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(1));
        let t_topk = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(1));
        assert_eq!(t_full, 12);
        assert_eq!(t_topk, t_full);

        // 2. No-tools guard blocks token 202 (highest logit) -> falls back to second highest (17).
        let logits2 = make_synthetic_logits(256);
        let mut p_block = plain_params(0.0);
        p_block.block_tools_when_none = true;
        p_block.has_tools = false;
        let (vals2, ids2) = simulate_gpu_topk(&logits2, 32, -1.0);
        sc_full.load_f32(&logits2);
        let t_full2 = sample_next_token(&mut sc_full, &p_block, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(2));
        let t_topk2 = sample_from_topk_candidates(&vals2, &ids2, &mut sc_topk, &p_block, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(2));
        assert_eq!(t_full2, 17);
        assert_eq!(t_topk2, t_full2);

        // 3. All -INFINITY -> returns token 0.
        let neg_inf = vec![f32::NEG_INFINITY; 64];
        let (vi, ii) = simulate_gpu_topk(&neg_inf, 16, -1.0);
        sc_full.load_f32(&neg_inf);
        let tf = sample_next_token(&mut sc_full, &p, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(3));
        let tk = sample_from_topk_candidates(&vi, &ii, &mut sc_topk, &p, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(3));
        assert_eq!(tf, 0);
        assert_eq!(tk, tf);
    }

    #[test]
    fn topk_sampling_matches_full_vocab_exact_rng_stream() {
        let sp = test_specials();
        let logits = make_synthetic_logits(256);
        let mut p = plain_params(0.7);
        p.top_k = 20;
        p.min_p = 0.05;
        p.top_p = 0.9;
        p.adaptive_target = 0.5;
        p.block_tools_when_none = true;

        let (vals, ids) = simulate_gpu_topk(&logits, 64, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 64);

        for seed in 0..50u64 {
            sc_full.load_f32(&logits);
            let mut st_full = SamplingState::new(true, None);
            let mut st_topk = SamplingState::new(true, None);
            let tf = sample_next_token(&mut sc_full, &p, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(seed));
            let tk = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(seed));
            assert_eq!(tk, tf, "mismatch on seed {seed}");
            assert_eq!(st_topk.adaptive_ema.to_bits(), st_full.adaptive_ema.to_bits(), "ema mismatch on seed {seed}");
        }
    }

    #[test]
    fn topk_dry_and_token_penalties_match_full_vocab() {
        let sp = test_specials();
        let logits = make_synthetic_logits(256);
        // Recent sequence repeats [10, 11, 17] and [10, 11, 42] so DRY heavily penalizes 17 & 42,
        // while presence/frequency/repetition also penalize 17, 42, 5.
        let recent = [10u32, 11, 17, 30, 10, 11, 42, 5, 5, 5, 10, 11];
        let mut p = plain_params(0.65);
        p.top_k = 16;
        p.min_p = 0.03;
        p.top_p = 0.92;
        p.presence_penalty = 0.4;
        p.frequency_penalty = 0.25;
        p.repetition_penalty = 1.15;
        p.dry_multiplier = 1.2;
        p.dry_base = 1.75;
        p.dry_allowed_length = 2;
        p.block_tools_when_none = true;

        let (vals, ids) = simulate_gpu_topk(&logits, 64, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 64);

        for seed in 0..40u64 {
            sc_full.load_f32(&logits);
            let mut st_full = SamplingState::new(false, None);
            let mut st_topk = SamplingState::new(false, None);
            let tf = sample_next_token(&mut sc_full, &p, &mut st_full, &sp, Some(&recent), &mut SmallRng::seed_from_u64(seed));
            let tk = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p, &mut st_topk, &sp, Some(&recent), &mut SmallRng::seed_from_u64(seed));
            assert_eq!(tk, tf, "DRY+penalty mismatch on seed {seed}");
            assert_eq!(st_topk.dry_penalized_steps, st_full.dry_penalized_steps);
            assert_eq!(st_topk.dry_penalized_steps, 1);
        }
    }

    #[test]
    fn topk_min_p_top_p_top_n_sigma_and_padding_match_full_vocab() {
        let sp = test_specials();
        // Vocab smaller than K=64 exercises negative sentinel padding in cand_ids.
        let logits = make_synthetic_logits(40);
        let mut p = plain_params(0.8);
        p.top_k = 12;
        p.min_p = 0.1;
        p.top_p = 0.85;
        p.top_n_sigma = 1.5;

        let (vals, ids) = simulate_gpu_topk(&logits, 64, p.top_n_sigma);
        assert!(ids[40..].iter().all(|&id| id == -1));
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 64);

        for seed in 0..40u64 {
            sc_full.load_f32(&logits);
            let mut st_full = SamplingState::new(false, None);
            let mut st_topk = SamplingState::new(false, None);
            let tf = sample_next_token(&mut sc_full, &p, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(seed));
            let tk = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(seed));
            assert_eq!(tk, tf, "top_n_sigma+padding mismatch on seed {seed}");
        }
    }

    #[test]
    fn topk_phase_aware_code_temp_and_thinking_budget() {
        let sp = test_specials();
        let logits = make_synthetic_logits(256);
        let (vals, ids) = simulate_gpu_topk(&logits, 64, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 64);

        // Thinking budget forces think_end (201).
        let mut p_bud = plain_params(0.7);
        p_bud.thinking_budget = 5;
        let mut st_full = SamplingState::new(true, None);
        let mut st_topk = SamplingState::new(true, None);
        st_full.think_tokens = 5;
        st_topk.think_tokens = 5;
        sc_full.load_f32(&logits);
        let tf = sample_next_token(&mut sc_full, &p_bud, &mut st_full, &sp, None, &mut SmallRng::seed_from_u64(9));
        let tk = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p_bud, &mut st_topk, &sp, None, &mut SmallRng::seed_from_u64(9));
        assert_eq!(tf, 201);
        assert_eq!(tk, 201);
        assert!(st_topk.thinking_budget_forced);
        assert!(!st_topk.in_think);

        // Phase-aware code temperature (in_think = false -> eff_temp = 0.3, eff_min_p = 0.03).
        let mut p_code = plain_params(0.8);
        p_code.code_temperature = Some(0.3);
        p_code.top_k = 20;
        for seed in 0..30u64 {
            sc_full.load_f32(&logits);
            let mut s1 = SamplingState::new(false, None);
            let mut s2 = SamplingState::new(false, None);
            let a = sample_next_token(&mut sc_full, &p_code, &mut s1, &sp, None, &mut SmallRng::seed_from_u64(seed));
            let b = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p_code, &mut s2, &sp, None, &mut SmallRng::seed_from_u64(seed));
            assert_eq!(b, a, "code_temperature mismatch on seed {seed}");
        }
    }

    #[test]
    fn topk_gt_128_fallback_matches_full_vocab() {
        let sp = test_specials();
        let logits = make_synthetic_logits(256);
        let recent = [10u32, 11, 17, 10, 11];
        let mut p = plain_params(0.75);
        p.top_k = 160;
        p.presence_penalty = 0.3;
        p.dry_multiplier = 0.9;
        let (vals, ids) = simulate_gpu_topk(&logits, 160, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 160);
        for seed in 0..20u64 {
            sc_full.load_f32(&logits);
            let mut s1 = SamplingState::new(false, None);
            let mut s2 = SamplingState::new(false, None);
            let a = sample_next_token(&mut sc_full, &p, &mut s1, &sp, Some(&recent), &mut SmallRng::seed_from_u64(seed));
            let b = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p, &mut s2, &sp, Some(&recent), &mut SmallRng::seed_from_u64(seed));
            assert_eq!(b, a, ">128 fallback mismatch on seed {seed}");
        }
    }

    #[test]
    fn gpu_dispatch_helpers_behave_as_expected() {
        let st = SamplingState::new(false, None);
        let p_greedy = plain_params(0.0);
        assert!(can_use_gpu_argmax(&p_greedy, &st, None));
        assert!(can_use_gpu_argmax(&p_greedy, &st, Some(&[1, 2, 3])));
        assert_eq!(recommended_gpu_topk(&p_greedy, &st, None, 0), Some(1));

        let mut p_greedy_pen = plain_params(0.0);
        p_greedy_pen.presence_penalty = 0.2;
        assert!(can_use_gpu_argmax(&p_greedy_pen, &st, None));
        assert!(!can_use_gpu_argmax(&p_greedy_pen, &st, Some(&[1, 2])));
        assert_eq!(recommended_gpu_topk(&p_greedy_pen, &st, Some(&[1, 2]), 0), Some(64));

        let mut p_default = SamplingParams::default();
        assert!(!can_use_gpu_argmax(&p_default, &st, Some(&[1, 2])));
        assert_eq!(recommended_gpu_topk(&p_default, &st, Some(&[1, 2]), 0), Some(64));
        p_default.top_k = 0;
        assert_eq!(recommended_gpu_topk(&p_default, &st, Some(&[1, 2]), 0), Some(128));
        p_default.top_k = 200;
        assert_eq!(recommended_gpu_topk(&p_default, &st, Some(&[1, 2]), 0), None);
        p_default.top_k = 20;
        assert_eq!(recommended_gpu_topk(&p_default, &st, None, 200), None);
    }

    #[test]
    fn dry_skipped_inside_tool_call_on_both_paths() {
        let sp = test_specials();
        let logits = make_synthetic_logits(256);
        let recent = [10u32, 11, 17, 10, 11];
        let mut p_dry = plain_params(0.6);
        p_dry.dry_multiplier = 2.5;
        p_dry.dry_allowed_length = 2;
        p_dry.top_k = 20;
        let mut p_nodry = p_dry.clone();
        p_nodry.dry_multiplier = 0.0;

        let (vals, ids) = simulate_gpu_topk(&logits, 64, -1.0);
        let mut sc_full = SamplerScratch::new(logits.len());
        let mut sc_topk = SamplerScratch::new_topk(logits.len(), 64);

        // Outside tool call: DRY activates on both paths.
        let mut st_think_f = SamplingState::new(true, None);
        let mut st_think_k = SamplingState::new(true, None);
        sc_full.load_f32(&logits);
        let _ = sample_next_token(&mut sc_full, &p_dry, &mut st_think_f, &sp, Some(&recent), &mut SmallRng::seed_from_u64(7));
        let _ = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p_dry, &mut st_think_k, &sp, Some(&recent), &mut SmallRng::seed_from_u64(7));
        assert_eq!(st_think_f.dry_penalized_steps, 1);
        assert_eq!(st_think_k.dry_penalized_steps, 1);

        // Inside tool call: DRY is skipped on both paths and matches dry_multiplier == 0.0.
        let mut st_tc_f = SamplingState::new(false, None);
        st_tc_f.in_tool_call = true;
        let mut st_tc_k = SamplingState::new(false, None);
        st_tc_k.in_tool_call = true;
        let mut st_ref = SamplingState::new(false, None);
        st_ref.in_tool_call = true;
        sc_full.load_f32(&logits);
        let tok_f = sample_next_token(&mut sc_full, &p_dry, &mut st_tc_f, &sp, Some(&recent), &mut SmallRng::seed_from_u64(7));
        let tok_k = sample_from_topk_candidates(&vals, &ids, &mut sc_topk, &p_dry, &mut st_tc_k, &sp, Some(&recent), &mut SmallRng::seed_from_u64(7));
        sc_full.load_f32(&logits);
        let tok_ref = sample_next_token(&mut sc_full, &p_nodry, &mut st_ref, &sp, Some(&recent), &mut SmallRng::seed_from_u64(7));
        assert_eq!(st_tc_f.dry_penalized_steps, 0);
        assert_eq!(st_tc_k.dry_penalized_steps, 0);
        assert_eq!(tok_f, tok_ref);
        assert_eq!(tok_k, tok_ref);
    }
}
