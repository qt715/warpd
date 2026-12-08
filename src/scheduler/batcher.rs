//! Dedicated GPU worker thread with iteration-level continuous batching (`C = 1..max_seqs`),
//! interleaved chunked prefill, radix checkpointing and the 3x periodic-tail loop circuit
//! breaker — exact port of `WarpContinuousBatcher` (`warp_engine/swarm_batcher.py`).
//!
//! The HTTP side talks to the worker only through channels: requests in, token / done / error
//! events out (`tokio::sync::mpsc`), so the async runtime never blocks on the GPU.

use super::pool::{PagedSwarmPool, ckpt_interval_for};
use super::radix::BLOCK_SIZE;
use crate::model::bundle::Bundle;
use crate::model::engine::{Engine, EngineOptions, GpuPoolBackend};
use crate::sampling::{
    BitmaskOutcome, MAX_GPU_TOPK, SamplerScratch, SamplingParams, SamplingState, SpecialTokenIds, ToolCallMatcher,
    can_use_gpu_argmax, recommended_gpu_topk, sample_from_topk_candidates, sample_next_token,
};
use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// `WarpGenerateResult` (fields used by the HTTP layer).
#[derive(Debug, Clone, Default)]
pub struct GenResult {
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub loops_executed: usize,
    pub ttft_s: f64,
    pub decode_s: f64,
    pub total_s: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub cached_tokens: usize,
    pub new_prompt_tokens: usize,
    pub thinking_route: String,
    pub think_tokens_used: usize,
    pub think_budget_hit: bool,
    pub hit_max_tokens: bool,
    pub grammar_jump_tokens: usize,
    pub dry_penalized_steps: usize,
}

#[derive(Debug)]
pub enum GenEvent {
    Token(u32),
    Done(Box<GenResult>),
    Error(String),
}

pub struct GenRequest {
    pub prompt_ids: Vec<u32>,
    pub starts_in_think: bool,
    pub num_loops: usize,
    pub max_new_tokens: usize,
    pub params: SamplingParams,
    pub tool_matcher: Option<ToolCallMatcher>,
    pub events: mpsc::UnboundedSender<GenEvent>,
    pub cancel: Arc<AtomicBool>,
    /// Optional per-step top-k logit capture (parity dumps).
    pub capture_topk: usize,
    pub captured: Option<mpsc::UnboundedSender<Vec<(u32, f32)>>>,
}

enum WorkerMsg {
    Generate(Box<GenRequest>),
    Stats(oneshot::Sender<Value>),
    Stop,
}

/// Static information about the loaded engine (for `/health`).
#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub device_index: i32,
    pub pci_bus_id: String,
    pub sm_count: i32,
    pub vram_total_gib: f64,
    pub vram_used_gib: f64,
    pub weights_bytes: usize,
    pub kv_bytes: usize,
    pub qsa_enabled: bool,
    pub qsa_top_k_blocks: usize,
    pub qsa_min_ctx: usize,
    pub qsa_block_size: usize,
    pub ncm_scales: usize,
    pub wsp_active: bool,
    pub overrefusal_layers: usize,
    pub num_splits: usize,
    pub vocab: usize,
    pub max_loops: usize,
    pub pool_tokens: usize,
    pub num_blocks: usize,
    pub load_time_s: f64,
}

pub struct BatcherHandle {
    tx: Sender<WorkerMsg>,
    thread: Option<JoinHandle<()>>,
    pub info: EngineInfo,
}

pub struct BatcherConfig {
    pub engine: EngineOptions,
    pub prefill_chunk: usize,
}

struct ActiveReq {
    req: Box<GenRequest>,
    state: SamplingState,
    rng: SmallRng,
    slot_id: usize,
    cached_tokens: usize,
    prefill_cursor: usize,
    generated: Vec<u32>,
    last_tok: u32,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    t_prefill_start: Option<Instant>,
    t_prefill_end: Option<Instant>,
}

struct Worker {
    engine: Engine,
    pool: PagedSwarmPool<GpuPoolBackend>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    specials: SpecialTokenIds,
    stop_ids: HashSet<u32>,
    prefill_chunk: usize,
    pending: VecDeque<(Box<GenRequest>, Instant)>,
    prefilling: VecDeque<ActiveReq>,
    active: Vec<ActiveReq>,
    scratch: Vec<SamplerScratch>,
    step_slots: Vec<u32>,
    step_toks: Vec<u32>,
    step_pos: Vec<u32>,
    peak_batch_size: usize,
    total_batched_steps: u64,
    total_tokens_generated: u64,
    total_grammar_jump_tokens: u64,
    total_dry_penalized_steps: u64,
}

fn new_active(req: Box<GenRequest>, t_submit: Instant) -> ActiveReq {
    let matcher = None;
    let mut a = ActiveReq {
        state: SamplingState::new(req.starts_in_think, matcher),
        rng: SmallRng::from_os_rng(),
        slot_id: usize::MAX,
        cached_tokens: 0,
        prefill_cursor: 0,
        generated: Vec::with_capacity(req.max_new_tokens.min(8192)),
        last_tok: 0,
        t_submit,
        t_first_tok: None,
        t_prefill_start: None,
        t_prefill_end: None,
        req,
    };
    a.state.tool_matcher = a.req.tool_matcher.take();
    a
}

/// Exact periodic-tail circuit breaker: stop runaway 3x verbatim loops.
pub fn hit_periodic_loop(g: &[u32]) -> bool {
    let n = g.len();
    if n < 48 || (n & 7) != 0 {
        return false;
    }
    let max_p = 192.min(n / 3);
    (16..=max_p).any(|p| g[n - p..] == g[n - 2 * p..n - p] && g[n - p..] == g[n - 3 * p..n - 2 * p])
}

impl Worker {
    fn cancelled(r: &GenRequest) -> bool {
        r.cancel.load(Ordering::Relaxed)
    }

    fn finish(&mut self, mut a: ActiveReq, err: Option<String>) {
        if a.slot_id != usize::MAX {
            if let Err(e) = self.pool.release_slot(a.slot_id, err.is_none()) {
                eprintln!("[warpd] release_slot({}) failed: {e:#}", a.slot_id);
            }
            a.slot_id = usize::MAX;
        }
        if let Some(e) = err {
            let _ = a.req.events.send(GenEvent::Error(e));
            return;
        }
        let t_end = Instant::now();
        let n_gen = a.generated.len();
        let since = |t: Instant| t_end.duration_since(t).as_secs_f64();
        let ttft = match a.t_first_tok {
            Some(t) => t.duration_since(a.t_submit).as_secs_f64(),
            None => since(a.t_submit),
        };
        let dec_dt = match a.t_first_tok {
            Some(t) => since(t).max(1e-6),
            None => since(a.t_submit).max(1e-6),
        };
        let pf_dt = match (a.t_prefill_start, a.t_prefill_end) {
            (Some(s), Some(e)) => e.duration_since(s).as_secs_f64().max(1e-6),
            _ => 1e-6,
        };
        let new_p = a.req.prompt_ids.len().saturating_sub(a.cached_tokens).max(1);
        let text = self.tokenizer.decode(&a.generated, true).unwrap_or_default();
        let stopped_by_eos = a.generated.last().is_some_and(|t| self.stop_ids.contains(t));
        let hit_max_tokens = !stopped_by_eos && n_gen >= a.req.max_new_tokens;
        let jumps = a.state.tool_matcher.as_ref().map(|m| m.forced_jump_tokens).unwrap_or(0);
        self.total_grammar_jump_tokens += jumps as u64;
        self.total_dry_penalized_steps += a.state.dry_penalized_steps as u64;
        let total = since(a.t_submit);
        let res = GenResult {
            completion_tokens: n_gen,
            prompt_tokens: a.req.prompt_ids.len(),
            loops_executed: a.req.num_loops,
            ttft_s: ttft,
            decode_s: dec_dt,
            total_s: total,
            decode_tok_s: if n_gen > 1 { (n_gen - 1) as f64 / dec_dt } else { n_gen as f64 / total.max(1e-6) },
            prefill_tok_s: new_p as f64 / pf_dt,
            cached_tokens: a.cached_tokens,
            new_prompt_tokens: new_p,
            thinking_route: if a.req.starts_in_think { "verbal".into() } else { "direct".into() },
            think_tokens_used: a.state.think_tokens,
            think_budget_hit: a.state.thinking_budget_forced,
            hit_max_tokens,
            grammar_jump_tokens: jumps,
            dry_penalized_steps: a.state.dry_penalized_steps,
            text,
            generated_ids: std::mem::take(&mut a.generated),
        };
        let _ = a.req.events.send(GenEvent::Done(Box::new(res)));
    }
}

/// Single-pass BF16 argmax over a contiguous slice (first index of maximum, matching `sample_next_token`).
#[inline]
fn argmax_bf16_slice(logits: &[u16], start_idx: usize, mut best_idx: usize, mut best_val: f32) -> (usize, f32) {
    for (off, &bits) in logits.iter().enumerate() {
        let x = f32::from_bits((bits as u32) << 16);
        if x > best_val {
            best_val = x;
            best_idx = start_idx + off;
        }
    }
    (best_idx, best_val)
}

#[inline]
fn argmax_bf16(logits: &[u16], blocked: Option<u32>) -> u32 {
    if let Some(b) = blocked.map(|x| x as usize).filter(|&b| b < logits.len()) {
        let (idx, val) = argmax_bf16_slice(&logits[..b], 0, 0, f32::NEG_INFINITY);
        let (idx, _) = argmax_bf16_slice(&logits[b + 1..], b + 1, idx, val);
        idx as u32
    } else {
        argmax_bf16_slice(logits, 0, 0, f32::NEG_INFINITY).0 as u32
    }
}

/// True when `sample_row` can run the zero-allocation single-pass BF16 greedy path with bit-exact parity.
#[inline]
fn can_fast_greedy(a: &ActiveReq, first: bool) -> bool {
    if a.req.capture_topk > 0 {
        return false;
    }
    let p = &a.req.params;
    if p.temperature > 0.0 {
        return false;
    }
    if a.state.tool_matcher.as_ref().is_some_and(|m| m.active) {
        return false;
    }
    if !first && !a.generated.is_empty() && (p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
        return false;
    }
    true
}

/// Page-aligned shared prefix length cacheable in the radix tree (always strictly `< min(a.len(), b.len())`).
#[inline]
fn max_cacheable_prefix(a: &[u32], b: &[u32]) -> usize {
    let limit = a.len().min(b.len()).saturating_sub(1);
    let common = a[..limit].iter().zip(&b[..limit]).take_while(|(x, y)| x == y).count();
    (common / BLOCK_SIZE) * BLOCK_SIZE
}

/// Remaining tokens for a request eligible for lockstep batched tail prefill (`1..=BLOCK_SIZE`,
/// with no intermediate page-checkpoint boundary strictly before `total_len`).
#[inline]
fn tail_rem(a: &ActiveReq) -> Option<usize> {
    let total_len = a.req.prompt_ids.len();
    let p_aligned = (total_len / BLOCK_SIZE) * BLOCK_SIZE;
    let rem = total_len.saturating_sub(a.prefill_cursor);
    if rem == 0 {
        return None;
    }
    if a.prefill_cursor >= p_aligned || (rem <= BLOCK_SIZE && a.prefill_cursor + rem == total_len) {
        Some(rem)
    } else {
        None
    }
}

/// Load one logits row, optionally capture its top-k (parity dumps), and run the sampler.
fn sample_row(scratch: &mut SamplerScratch, specials: &SpecialTokenIds, a: &mut ActiveReq, logits: &[u16], first: bool) -> u32 {
    if can_fast_greedy(a, first) {
        let p = &a.req.params;
        if p.thinking_budget > 0
            && a.state.in_think
            && a.state.think_tokens >= p.thinking_budget
            && let Some(te) = specials.think_end.filter(|&t| (t as usize) < logits.len())
        {
            a.state.thinking_budget_forced = true;
            a.state.advance(te, specials);
            return te;
        }
        let blocked = if !p.has_tools && p.block_tools_when_none { specials.tool_call_start } else { None };
        let tid = argmax_bf16(logits, blocked);
        a.state.advance(tid, specials);
        return tid;
    }
    scratch.load_bf16(logits);
    if a.req.capture_topk > 0
        && let Some(tx) = &a.req.captured
    {
        let lg = &scratch.logits;
        let k = a.req.capture_topk.min(lg.len());
        let mut idx: Vec<u32> = (0..lg.len() as u32).collect();
        idx.select_nth_unstable_by(k - 1, |&x, &y| lg[y as usize].total_cmp(&lg[x as usize]).then(x.cmp(&y)));
        idx.truncate(k);
        idx.sort_unstable_by(|&x, &y| lg[y as usize].total_cmp(&lg[x as usize]).then(x.cmp(&y)));
        let _ = tx.send(idx.iter().map(|&i| (i, lg[i as usize])).collect());
    }
    let recent = if first { None } else { Some(a.generated.as_slice()) };
    sample_next_token(scratch, &a.req.params, &mut a.state, specials, recent, &mut a.rng)
}

impl Worker {
    /// Admit pending requests into free slots, deferring duplicate-prefix followers while an in-flight
    /// leader in `self.prefilling` has not yet checkpointed their shared prefix into the radix tree.
    fn admit_pending(&mut self) {
        let mut deferred = VecDeque::new();
        while let Some((req, t_submit)) = self.pending.pop_front() {
            if Self::cancelled(&req) {
                self.finish(new_active(req, t_submit), None);
                continue;
            }
            if !self.pool.has_available_slot() {
                deferred.push_back((req, t_submit));
                break;
            }
            // If a leader in `self.prefilling` is still prefilling a shared cacheable prefix, wait
            // for the leader to checkpoint it so followers hit Radix instead of prefilling redundantly.
            let wait_for_leader = self.prefilling.iter().any(|leader| {
                leader.req.num_loops == req.num_loops
                    && max_cacheable_prefix(&leader.req.prompt_ids, &req.prompt_ids) > leader.prefill_cursor
            });
            if wait_for_leader {
                deferred.push_back((req, t_submit));
                continue;
            }
            let mut a = new_active(req, t_submit);
            match self.pool.acquire_slot(&a.req.prompt_ids, a.req.num_loops, false) {
                Ok(Some((slot, matched))) => {
                    a.slot_id = slot;
                    a.cached_tokens = matched;
                    a.prefill_cursor = matched;
                    a.t_prefill_start = Some(Instant::now());
                    self.prefilling.push_back(a);
                }
                Ok(None) => {
                    let req = a.req;
                    deferred.push_back((req, t_submit));
                    break;
                }
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }
        while let Some(item) = deferred.pop_back() {
            self.pending.push_front(item);
        }
    }

    /// Advance prefill work: prefers lockstep batched tail prefill (CUDA-graphed `B`-way `decode_step`)
    /// when `>= 2` same-`num_loops` requests have short uncached tails (`max_rem <= B`), eliminating
    /// serialized `C=16` burst TTFT; otherwise advances one request by one prefill chunk.
    fn step_prefill_work(&mut self) -> bool {
        if self.step_prefill_batched_tails() {
            return true;
        }
        self.step_prefill_one_chunk()
    }

    /// Advance a group of `B >= 2` short-tail prefilling requests by 1 token in lockstep via `decode_step`.
    fn step_prefill_batched_tails(&mut self) -> bool {
        let mut i = 0;
        while i < self.prefilling.len() {
            if Self::cancelled(&self.prefilling[i].req) {
                let a = self.prefilling.remove(i).unwrap();
                self.finish(a, None);
            } else {
                i += 1;
            }
        }
        if self.prefilling.len() < 2 {
            return false;
        }
        let max_b = self.engine.opts.max_seqs;
        let mut best: Option<(usize, usize)> = None;
        for a in &self.prefilling {
            if tail_rem(a).is_none() {
                continue;
            }
            let nl = a.req.num_loops;
            if best.is_some_and(|(bnl, _)| bnl == nl) {
                continue;
            }
            let mut cnt = 0usize;
            let mut max_rem = 0usize;
            for x in &self.prefilling {
                if x.req.num_loops == nl
                    && let Some(rem) = tail_rem(x)
                {
                    cnt += 1;
                    max_rem = max_rem.max(rem);
                    if cnt == max_b {
                        break;
                    }
                }
            }
            if cnt >= 2 && max_rem <= cnt && best.is_none_or(|(_, bc)| cnt > bc) {
                best = Some((nl, cnt));
            }
        }
        let Some((n_loops, target_cnt)) = best else {
            return false;
        };
        let mut batch = Vec::with_capacity(target_cnt);
        let mut kept = VecDeque::with_capacity(self.prefilling.len());
        while let Some(a) = self.prefilling.pop_front() {
            if batch.len() < target_cnt && a.req.num_loops == n_loops && tail_rem(&a).is_some() {
                batch.push(a);
            } else {
                kept.push_back(a);
            }
        }
        self.prefilling = kept;

        self.step_slots.clear();
        self.step_toks.clear();
        self.step_pos.clear();
        let mut ready = Vec::with_capacity(batch.len());
        for a in batch {
            let slot = a.slot_id;
            let pos = self.pool.slots[slot].seq_len;
            match self.pool.ensure_blocks(slot, pos + 1) {
                Ok(true) => {
                    self.step_slots.push(slot as u32);
                    self.step_toks.push(a.req.prompt_ids[a.prefill_cursor]);
                    self.step_pos.push(pos as u32);
                    ready.push(a);
                }
                Ok(false) => {
                    self.finish(a, Some(format!("PagedSwarmPool out of KV blocks during prefill (pos={pos})")));
                }
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }
        if ready.is_empty() {
            return true;
        }
        let b = ready.len();
        // Keep logits device-resident; finishing rows sample directly on GPU (no 497 KB/row D2H).
        if let Err(e) = self.engine.decode_step_device(&self.step_slots, &self.step_toks, &self.step_pos, n_loops) {
            let msg = format!("{e:#}");
            for a in ready {
                self.finish(a, Some(msg.clone()));
            }
            return true;
        }
        let mut want_sample = vec![false; b];
        let mut any_sample = false;
        let mut ckpt_errs: Vec<Option<String>> = vec![None; b];
        for (bi, a) in ready.iter_mut().enumerate() {
            let slot = a.slot_id;
            let tok = a.req.prompt_ids[a.prefill_cursor];
            {
                let s = &mut self.pool.slots[slot];
                s.seq_len += 1;
                s.tokens.push(tok);
            }
            a.prefill_cursor += 1;
            let total_len = a.req.prompt_ids.len();
            let p_aligned = (total_len / BLOCK_SIZE) * BLOCK_SIZE;
            if a.prefill_cursor > 0
                && a.prefill_cursor.is_multiple_of(BLOCK_SIZE)
                && (a.prefill_cursor == p_aligned
                    || a.prefill_cursor - self.pool.slots[slot].last_ckpt_tokens >= ckpt_interval_for(a.prefill_cursor))
                && let Err(e) = self.pool.checkpoint_slot(slot)
            {
                ckpt_errs[bi] = Some(format!("{e:#}"));
                continue;
            }
            if a.prefill_cursor == total_len {
                a.t_prefill_end = Some(Instant::now());
                want_sample[bi] = true;
                any_sample = true;
            }
        }
        let sampled = if any_sample {
            match self.sample_device_rows(&mut ready, &want_sample, true) {
                Ok(s) => s,
                Err(e) => {
                    let msg = format!("{e:#}");
                    for a in ready {
                        self.finish(a, Some(msg.clone()));
                    }
                    return true;
                }
            }
        } else {
            vec![None; b]
        };
        let mut remaining = Vec::new();
        for ((mut a, tok_opt), err_opt) in ready.into_iter().zip(sampled).zip(ckpt_errs) {
            if let Some(err) = err_opt {
                self.finish(a, Some(err));
                continue;
            }
            if let Some(first) = tok_opt {
                a.t_first_tok = Some(Instant::now());
                a.generated.push(first);
                a.last_tok = first;
                self.total_tokens_generated += 1;
                let _ = a.req.events.send(GenEvent::Token(first));
                if self.stop_ids.contains(&first) || a.generated.len() >= a.req.max_new_tokens {
                    self.finish(a, None);
                } else {
                    self.active.push(a);
                }
            } else {
                remaining.push(a);
            }
        }
        for a in remaining.into_iter().rev() {
            self.prefilling.push_front(a);
        }
        true
    }

    /// Advance one prefilling request by up to `chunk_limit` tokens (adaptive idle vs active chunk size).
    fn step_prefill_one_chunk(&mut self) -> bool {
        let Some(mut a) = self.prefilling.pop_front() else { return false };
        if Self::cancelled(&a.req) {
            self.finish(a, None);
            return true;
        }
        match self.prefill_chunk_for(&mut a) {
            Err(e) => self.finish(a, Some(format!("{e:#}"))),
            Ok(None) => self.prefilling.push_front(a),
            Ok(Some(first)) => {
                a.t_first_tok = Some(Instant::now());
                a.generated.push(first);
                a.last_tok = first;
                self.total_tokens_generated += 1;
                let _ = a.req.events.send(GenEvent::Token(first));
                if self.stop_ids.contains(&first) || a.generated.len() >= a.req.max_new_tokens {
                    self.finish(a, None);
                } else {
                    self.active.push(a);
                }
            }
        }
        true
    }

    /// Returns the first sampled token once the prompt is fully prefilled.
    fn prefill_chunk_for(&mut self, a: &mut ActiveReq) -> Result<Option<u32>> {
        let total_len = a.req.prompt_ids.len();
        // Use the larger idle chunk (up to 2048 on >=24 GiB GPUs) when no decode requests are active
        // so cold TTFT minimizes weight reads; keep `self.prefill_chunk` (512) while decode is active for smooth ITL.
        let chunk_limit = if self.active.is_empty() { self.engine.max_prefill_chunk() } else { self.prefill_chunk };
        let mut end_c = total_len.min(a.prefill_cursor + chunk_limit);
        // Align to the final full page so the prompt boundary is always checkpointed.
        let p_aligned = (total_len / BLOCK_SIZE) * BLOCK_SIZE;
        if a.prefill_cursor < p_aligned && p_aligned < end_c {
            end_c = p_aligned;
        }
        let slot = a.slot_id;
        let pos0 = self.pool.slots[slot].seq_len;
        let l = end_c - a.prefill_cursor;
        if !self.pool.ensure_blocks(slot, pos0 + l)? {
            return Err(anyhow!("PagedSwarmPool out of KV blocks during prefill (pos0={pos0}, L={l})"));
        }
        let chunk = &a.req.prompt_ids[a.prefill_cursor..end_c];
        if end_c < total_len {
            self.engine.prefill_chunk_no_logits(slot as u32, pos0, chunk, a.req.num_loops)?;
        } else {
            self.engine.prefill_chunk_device(slot as u32, pos0, chunk, a.req.num_loops)?;
        }
        let s = &mut self.pool.slots[slot];
        s.seq_len += l;
        s.tokens.extend_from_slice(chunk);
        a.prefill_cursor = end_c;
        if end_c > 0 && end_c.is_multiple_of(BLOCK_SIZE) {
            let interval = ckpt_interval_for(end_c);
            if end_c == p_aligned || end_c - self.pool.slots[slot].last_ckpt_tokens >= interval {
                self.pool.checkpoint_slot(slot)?;
            }
        }
        if a.prefill_cursor < total_len {
            return Ok(None);
        }
        a.t_prefill_end = Some(Instant::now());
        let tok = self.sample_device_rows(std::slice::from_mut(a), &[true], true)?[0].expect("sampled first token");
        Ok(Some(tok))
    }
    fn step_decode_active(&mut self) {
        if self.active.is_empty() {
            return;
        }
        let mut still = Vec::with_capacity(self.active.len());
        for a in std::mem::take(&mut self.active) {
            if Self::cancelled(&a.req) {
                self.finish(a, None);
            } else {
                still.push(a);
            }
        }
        let mut groups: Vec<(usize, Vec<ActiveReq>)> = Vec::new();
        for a in still {
            match groups.iter_mut().find(|(t, _)| *t == a.req.num_loops) {
                Some((_, v)) => v.push(a),
                None => groups.push((a.req.num_loops, vec![a])),
            }
        }
        let mut next_active = Vec::new();
        for (n_loops, mut reqs) in groups {
            let b = reqs.len();
            self.peak_batch_size = self.peak_batch_size.max(b);
            match self.decode_group(&mut reqs, n_loops) {
                Err(e) => {
                    let msg = format!("{e:#}");
                    for r in reqs {
                        self.finish(r, Some(msg.clone()));
                    }
                    continue;
                }
                Ok(sampled) => {
                    self.total_batched_steps += 1;
                    for (mut r, nxt) in reqs.into_iter().zip(sampled) {
                        r.generated.push(nxt);
                        r.last_tok = nxt;
                        self.total_tokens_generated += 1;
                        let _ = r.req.events.send(GenEvent::Token(nxt));
                        let n_gen = r.generated.len();
                        if self.stop_ids.contains(&nxt) || n_gen >= r.req.max_new_tokens || hit_periodic_loop(&r.generated) {
                            self.finish(r, None);
                            continue;
                        }
                        // Lightweight periodic decode checkpoint so long replies also hit the radix tree.
                        let s = &self.pool.slots[r.slot_id];
                        if !s.is_multimodal
                            && s.seq_len.is_multiple_of(64)
                            && let Err(e) = self.pool.checkpoint_slot(r.slot_id)
                        {
                            self.finish(r, Some(format!("{e:#}")));
                            continue;
                        }
                        next_active.push(r);
                    }
                }
            }
        }
        self.active = next_active;
    }

    /// One lockstep decode step for a same-`num_loops` group; returns the sampled tokens.
    fn decode_group(&mut self, reqs: &mut [ActiveReq], n_loops: usize) -> Result<Vec<u32>> {
        let b = reqs.len();
        self.step_slots.clear();
        self.step_toks.clear();
        self.step_pos.clear();
        for r in reqs.iter() {
            let pos = self.pool.slots[r.slot_id].seq_len;
            if !self.pool.ensure_blocks(r.slot_id, pos + 1)? {
                return Err(anyhow!("PagedSwarmPool out of KV blocks at seq_len={}", pos + 1));
            }
            self.step_slots.push(r.slot_id as u32);
            self.step_toks.push(r.last_tok);
            self.step_pos.push(pos as u32);
        }
        self.engine.decode_step_device(&self.step_slots, &self.step_toks, &self.step_pos, n_loops)?;
        for r in reqs.iter() {
            let s = &mut self.pool.slots[r.slot_id];
            s.seq_len += 1;
            s.tokens.push(r.last_tok);
        }
        let want = vec![true; b];
        let sampled = self.sample_device_rows(reqs, &want, false)?;
        Ok(sampled.into_iter().map(|t| t.expect("sampled decode token")).collect())
    }

    /// Sample all rows marked in `want_sample` directly from device-resident `ws.logits[0..b]`.
    /// Uses GPU argmax (4 B/row) or GPU top-K (8*K B/row) + GPU grammar bitmasking; falls back
    /// to full-vocab CPU `sample_row` only when `top_k > MAX_GPU_TOPK` or raw parity capture
    /// overlaps with active grammar / `top_n_sigma`.
    fn sample_device_rows(&mut self, reqs: &mut [ActiveReq], want_sample: &[bool], first: bool) -> Result<Vec<Option<u32>>> {
        let b = reqs.len();
        let v = self.engine.cfg.vocab;
        let mut out: Vec<Option<u32>> = vec![None; b];

        let needs_cpu_fallback = reqs.iter().enumerate().any(|(bi, r)| {
            if !want_sample[bi] {
                return false;
            }
            let recent = if first { None } else { Some(r.generated.as_slice()) };
            let no_gpu_topk = recommended_gpu_topk(&r.req.params, &r.state, recent, r.req.capture_topk).is_none();
            let raw_capture_conflict = r.req.capture_topk > 0
                && (r.state.tool_matcher.as_ref().is_some_and(|m| m.active) || r.req.params.top_n_sigma > 0.0);
            no_gpu_topk || raw_capture_conflict
        });
        if needs_cpu_fallback {
            let logits = self.engine.fetch_logits(b)?;
            for (bi, r) in reqs.iter_mut().enumerate() {
                if want_sample[bi] {
                    out[bi] = Some(sample_row(&mut self.scratch[r.slot_id], &self.specials, r, &logits[bi * v..(bi + 1) * v], first));
                }
            }
            return Ok(out);
        }

        // 1. Resolve hard thinking budget and active llguidance grammar (jump-forward or GPU bitmask).
        for (bi, r) in reqs.iter_mut().enumerate() {
            if !want_sample[bi] {
                continue;
            }
            if r.req.params.thinking_budget > 0
                && r.state.in_think
                && r.state.think_tokens >= r.req.params.thinking_budget
                && let Some(te) = self.specials.think_end.filter(|&t| (t as usize) < v)
            {
                r.state.thinking_budget_forced = true;
                r.state.advance(te, &self.specials);
                out[bi] = Some(te);
                continue;
            }
            if let Some(m) = r.state.tool_matcher.as_mut()
                && m.active
            {
                match m.compute_bitmask(v, self.specials.tool_call_end) {
                    BitmaskOutcome::Inactive => {}
                    BitmaskOutcome::Forced(t) => {
                        r.state.advance(t, &self.specials);
                        out[bi] = Some(t);
                        continue;
                    }
                    BitmaskOutcome::Mask(vob) => {
                        self.engine.apply_row_bitmask_gpu(bi, vob.as_slice())?;
                    }
                }
            }
        }

        let mut any_unresolved = false;
        let mut all_gpu_argmax = true;
        let mut k_max = 1usize;
        let mut unresolved = vec![false; b];
        let mut sigmas = vec![-1.0f32; b];
        let mut first_sigma: Option<f32> = None;
        let mut mixed_sigma = false;

        for (bi, r) in reqs.iter().enumerate() {
            if !want_sample[bi] || out[bi].is_some() {
                continue;
            }
            any_unresolved = true;
            unresolved[bi] = true;
            let recent = if first { None } else { Some(r.generated.as_slice()) };
            if r.req.capture_topk > 0 || !can_use_gpu_argmax(&r.req.params, &r.state, recent) {
                all_gpu_argmax = false;
            }
            let rk = recommended_gpu_topk(&r.req.params, &r.state, recent, r.req.capture_topk).unwrap_or(MAX_GPU_TOPK);
            k_max = k_max.max(rk);
            let s = if r.req.params.top_n_sigma > 0.0 && r.req.params.temperature > 0.0 {
                r.req.params.top_n_sigma
            } else {
                -1.0
            };
            sigmas[bi] = s;
            match first_sigma {
                None => first_sigma = Some(s),
                Some(prev) if prev.to_bits() != s.to_bits() => mixed_sigma = true,
                _ => {}
            }
        }
        if !any_unresolved {
            return Ok(out);
        }

        // 2. Pure GPU argmax fast path (4*B bytes D2H total).
        if all_gpu_argmax {
            let ids_copy: Vec<i32> = self.engine.gpu_argmax(b)?.to_vec();
            for (bi, r) in reqs.iter_mut().enumerate() {
                if !unresolved[bi] {
                    continue;
                }
                let mut tid = ids_copy[bi].max(0) as u32;
                if !r.req.params.has_tools
                    && r.req.params.block_tools_when_none
                    && Some(tid) == self.specials.tool_call_start
                {
                    let (_, top2_ids) = self.engine.gpu_topk_row(bi, 2, -1.0)?;
                    tid = top2_ids.iter().copied().find(|&id| id >= 0 && id as u32 != tid).unwrap_or(0) as u32;
                }
                r.state.advance(tid, &self.specials);
                out[bi] = Some(tid);
            }
            return Ok(out);
        }

        // 3. GPU top-K path (8*K*B bytes D2H) + microsecond CPU sampling over <= 128 candidates.
        let (vals, ids) = if mixed_sigma {
            self.engine.gpu_topk_per_row(b, k_max, &unresolved, &sigmas)?
        } else {
            self.engine.gpu_topk(b, k_max, first_sigma.unwrap_or(-1.0))?
        };
        for (bi, r) in reqs.iter_mut().enumerate() {
            if !unresolved[bi] {
                continue;
            }
            let row_vals = &vals[bi * k_max..(bi + 1) * k_max];
            let row_ids = &ids[bi * k_max..(bi + 1) * k_max];
            if r.req.capture_topk > 0
                && let Some(tx) = &r.req.captured
            {
                let cap: Vec<(u32, f32)> = row_vals
                    .iter()
                    .zip(row_ids.iter())
                    .take(r.req.capture_topk)
                    .filter(|&(_, &id)| id >= 0)
                    .map(|(&val, &id)| (id as u32, val))
                    .collect();
                let _ = tx.send(cap);
            }
            let recent = if first { None } else { Some(r.generated.as_slice()) };
            let tid = sample_from_topk_candidates(
                row_vals,
                row_ids,
                &mut self.scratch[r.slot_id],
                &r.req.params,
                &mut r.state,
                &self.specials,
                recent,
                &mut r.rng,
            );
            out[bi] = Some(tid);
        }
        Ok(out)
    }

    fn stats(&self) -> Value {
        json!({
            "enabled": true,
            "active_seqs": self.active.len(),
            "prefilling_seqs": self.prefilling.len(),
            "queued_reqs": self.pending.len(),
            "peak_batch_size": self.peak_batch_size,
            "total_batched_steps": self.total_batched_steps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_grammar_jump_tokens": self.total_grammar_jump_tokens,
            "total_dry_penalized_steps": self.total_dry_penalized_steps,
            "cuda_graphs": self.engine.num_graphs(),
            // Queried on the worker thread (its CUDA device is current): never from HTTP threads.
            "vram_used_gib": self.engine.vram_report().map(|(u, _)| (u * 100.0).round() / 100.0).unwrap_or(-1.0),
            "pool": self.pool.stats(),
        })
    }

    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        match msg {
            WorkerMsg::Generate(r) => self.pending.push_back((r, Instant::now())),
            WorkerMsg::Stats(tx) => {
                let _ = tx.send(self.stats());
            }
            WorkerMsg::Stop => return false,
        }
        true
    }

    fn run(mut self, rx: Receiver<WorkerMsg>) {
        loop {
            if self.active.is_empty() && self.prefilling.is_empty() && self.pending.is_empty() {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(m) => {
                        if !self.handle_msg(m) {
                            return;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            while let Ok(m) = rx.try_recv() {
                if !self.handle_msg(m) {
                    return;
                }
            }
            self.admit_pending();
            if self.active.is_empty() && !self.prefilling.is_empty() {
                // Drain burst prefills for up to 0.5 s so short C=16 bursts join one decode batch.
                let t_lock = Instant::now();
                while !self.prefilling.is_empty() && t_lock.elapsed() < Duration::from_millis(500) {
                    self.step_prefill_work();
                    while let Ok(m) = rx.try_recv() {
                        if !self.handle_msg(m) {
                            return;
                        }
                    }
                    self.admit_pending();
                }
            } else {
                self.step_prefill_work();
            }
            self.step_decode_active();
        }
    }
}

impl BatcherHandle {
    /// Spawn the GPU worker: it loads the bundle on its own thread (CUDA context lives there).
    pub fn spawn(
        bundle_dir: PathBuf,
        cfg: BatcherConfig,
        tokenizer: Arc<tokenizers::Tokenizer>,
        specials: SpecialTokenIds,
        stop_ids: HashSet<u32>,
    ) -> Result<Self> {
        let (tx, rx) = unbounded::<WorkerMsg>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<EngineInfo>>();
        let thread = std::thread::Builder::new().name("warpd-gpu-worker".into()).spawn(move || {
            let built: Result<Worker> = (|| {
                let bundle = Bundle::open(&bundle_dir)?;
                let (engine, backend, (max_gpu, max_cpu)) = Engine::load(&bundle, cfg.engine.clone())?;
                let max_seq_len = cfg.engine.max_ctx + cfg.engine.max_new_tokens;
                let pool =
                    PagedSwarmPool::new(backend, cfg.engine.max_seqs, engine.kv.num_blocks * BLOCK_SIZE, max_seq_len, max_gpu, max_cpu);
                let scratch = (0..cfg.engine.max_seqs).map(|_| SamplerScratch::new(engine.cfg.vocab)).collect();
                let max_b = cfg.engine.max_seqs;
                Ok(Worker {
                    engine,
                    pool,
                    tokenizer,
                    specials,
                    stop_ids,
                    prefill_chunk: cfg.prefill_chunk,
                    pending: VecDeque::new(),
                    prefilling: VecDeque::new(),
                    active: Vec::new(),
                    scratch,
                    step_slots: Vec::with_capacity(max_b),
                    step_toks: Vec::with_capacity(max_b),
                    step_pos: Vec::with_capacity(max_b),
                    peak_batch_size: 0,
                    total_batched_steps: 0,
                    total_tokens_generated: 0,
                    total_grammar_jump_tokens: 0,
                    total_dry_penalized_steps: 0,
                })
            })();
            match built {
                Ok(w) => {
                    let (used, total) = w.engine.vram_report().unwrap_or((0.0, 0.0));
                    let e = &w.engine;
                    let info = EngineInfo {
                        device_index: e.device.index,
                        pci_bus_id: e.device.pci_bus_id.clone(),
                        sm_count: e.device.sm_count,
                        vram_total_gib: total,
                        vram_used_gib: used,
                        weights_bytes: e.w.uploaded_bytes,
                        kv_bytes: e.kv.bytes(),
                        qsa_enabled: e.w.qsa_enabled,
                        qsa_top_k_blocks: e.opts.qsa_top_k_blocks,
                        qsa_min_ctx: e.opts.qsa_min_ctx,
                        qsa_block_size: e.w.qsa_block_size,
                        ncm_scales: e.w.ncm.len(),
                        wsp_active: e.w.wsp.is_some(),
                        overrefusal_layers: e.w.layers.iter().filter(|l| l.overrefusal_dir.is_some()).count(),
                        num_splits: e.num_splits,
                        vocab: e.cfg.vocab,
                        max_loops: e.cfg.max_loops,
                        pool_tokens: w.pool.pool_tokens,
                        num_blocks: w.pool.num_blocks,
                        load_time_s: e.load_time_s,
                    };
                    let _ = ready_tx.send(Ok(info));
                    w.run(rx);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })?;
        let info = ready_rx.recv().map_err(|_| anyhow!("GPU worker exited during load"))??;
        Ok(Self { tx, thread: Some(thread), info })
    }

    pub fn submit(&self, req: GenRequest) -> Result<()> {
        self.tx.send(WorkerMsg::Generate(Box::new(req))).map_err(|_| anyhow!("GPU worker stopped"))
    }

    pub async fn stats(&self) -> Value {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(WorkerMsg::Stats(tx)).is_err() {
            return json!({"enabled": false, "error": "worker stopped"});
        }
        rx.await.unwrap_or_else(|_| json!({"enabled": false}))
    }

    pub fn stop(&mut self) {
        let _ = self.tx.send(WorkerMsg::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for BatcherHandle {
    fn drop(&mut self) {
        self.stop();
    }
}
