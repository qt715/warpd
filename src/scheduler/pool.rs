//! `PagedSwarmPool`: shared paged Q4 KV block allocator (16-token pages) + isolated per-sequence
//! looped DeltaNet / Conv1d slots + HybridRadixTree V2 — exact port of the pool half of
//! `warp_engine/swarm_batcher.py`. Device side-effects go through [`PoolBackend`].

use super::radix::{BLOCK_SIZE, CkptBackend, HybridRadixCache, NodeId};
use anyhow::Result;
use serde_json::{Value, json};

/// Device hooks the pool needs besides checkpoint movement.
pub trait PoolBackend: CkptBackend {
    /// Write `blocks` into `block_tables[slot, start..start+len]`.
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()>;
    /// Zero the DeltaNet + Conv1d recurrent state of `slot`.
    fn zero_recurrent(&mut self, slot: usize) -> Result<()>;
}

#[derive(Debug, Clone, Default)]
pub struct SlotMeta {
    pub slot_id: usize,
    pub active: bool,
    pub tokens: Vec<u32>,
    pub num_loops: usize,
    pub blocks: Vec<u32>,
    pub seq_len: usize,
    pub is_multimodal: bool,
    pub radix_node: Option<NodeId>,
    pub radix_shared_blocks: usize,
    pub last_ckpt_tokens: usize,
}

pub struct PagedSwarmPool<B: PoolBackend> {
    pub max_seqs: usize,
    pub max_seq_len: usize,
    pub max_blocks_per_seq: usize,
    pub num_blocks: usize,
    pub pool_tokens: usize,
    pub free_blocks: Vec<u32>,
    pub slots: Vec<SlotMeta>,
    pub radix: HybridRadixCache,
    pub backend: B,
    pub dn_dtype: &'static str,
}

/// Python: 512-token checkpoints up to 4K tokens, 2048-token checkpoints beyond.
pub fn ckpt_interval_for(seq_len: usize) -> usize {
    if seq_len <= 4096 { 512 } else { 2048 }
}

impl<B: PoolBackend> PagedSwarmPool<B> {
    pub fn new(backend: B, max_seqs: usize, pool_tokens: usize, max_seq_len: usize, max_gpu_ckpts: usize, max_cpu_ckpts: usize) -> Self {
        let num_blocks = (pool_tokens / BLOCK_SIZE).max(64);
        Self {
            max_seqs,
            max_seq_len,
            max_blocks_per_seq: max_seq_len.div_ceil(BLOCK_SIZE),
            num_blocks,
            pool_tokens: num_blocks * BLOCK_SIZE,
            free_blocks: (0..num_blocks as u32).rev().collect(),
            slots: (0..max_seqs).map(|i| SlotMeta { slot_id: i, num_loops: 3, ..Default::default() }).collect(),
            radix: HybridRadixCache::new(max_gpu_ckpts, max_cpu_ckpts),
            backend,
            dn_dtype: "bfloat16",
        }
    }

    pub fn has_available_slot(&self) -> bool {
        self.slots.iter().any(|s| !s.active)
    }

    /// Acquire a free slot, restoring the deepest checkpointed radix prefix when available.
    /// Returns `(slot_id, matched_tokens)`.
    pub fn acquire_slot(&mut self, prompt: &[u32], num_loops: usize, is_multimodal: bool) -> Result<Option<(usize, usize)>> {
        let Some(sid) = self.slots.iter().position(|s| !s.active) else { return Ok(None) };
        {
            let s = &mut self.slots[sid];
            s.active = true;
            s.num_loops = num_loops;
            s.is_multimodal = is_multimodal;
            s.radix_node = None;
            s.radix_shared_blocks = 0;
            s.last_ckpt_tokens = 0;
            s.blocks.clear();
            s.tokens.clear();
            s.seq_len = 0;
        }
        if !is_multimodal
            && prompt.len() > BLOCK_SIZE
            && let Some(m) = self.radix.match_prefix(prompt, num_loops)
        {
            if self.radix.restore_checkpoint(m.node, sid, &mut self.backend)? {
                let s = &mut self.slots[sid];
                s.radix_node = Some(m.node);
                s.radix_shared_blocks = m.blocks.len();
                s.blocks = m.blocks.clone();
                s.tokens = prompt[..m.matched_tokens].to_vec();
                s.seq_len = m.matched_tokens;
                s.last_ckpt_tokens = m.matched_tokens;
                self.backend.set_block_table(sid, 0, &m.blocks)?;
                return Ok(Some((sid, m.matched_tokens)));
            }
            self.radix.dec_lock(Some(m.node));
        }
        self.backend.zero_recurrent(sid)?;
        Ok(Some((sid, 0)))
    }

    /// Insert every full page of `slot` into the radix tree and snapshot its recurrent state.
    pub fn checkpoint_slot(&mut self, slot_id: usize) -> Result<()> {
        let s = &self.slots[slot_id];
        if s.is_multimodal || s.seq_len < BLOCK_SIZE || !s.seq_len.is_multiple_of(BLOCK_SIZE) || s.seq_len <= s.last_ckpt_tokens {
            return Ok(());
        }
        let n_pages = s.seq_len / BLOCK_SIZE;
        if s.blocks.len() < n_pages || s.tokens.len() < s.seq_len {
            return Ok(());
        }
        let tokens = s.tokens[..s.seq_len].to_vec();
        let blocks = s.blocks[..n_pages].to_vec();
        let (num_loops, shared, old_node) = (s.num_loops, s.radix_shared_blocks, s.radix_node);
        let (new_node, canonical, dup) = self.radix.insert_prefix(&tokens, &blocks, num_loops, slot_id, shared, &mut self.backend)?;
        if !dup.is_empty() {
            self.free_blocks.extend_from_slice(&dup);
        }
        if let Some(nn) = new_node {
            self.radix.inc_lock(Some(nn));
            if old_node.is_some() {
                self.radix.dec_lock(old_node);
            }
            let s = &mut self.slots[slot_id];
            s.radix_node = Some(nn);
            s.radix_shared_blocks = canonical.len();
            s.blocks[..canonical.len()].copy_from_slice(&canonical);
            s.last_ckpt_tokens = s.seq_len;
            self.backend.set_block_table(slot_id, 0, &canonical)?;
        }
        Ok(())
    }

    /// Ensure `slot` owns enough pages for `target_seq_len`, evicting radix leaves if needed.
    pub fn ensure_blocks(&mut self, slot_id: usize, target_seq_len: usize) -> Result<bool> {
        let need = target_seq_len.div_ceil(BLOCK_SIZE);
        if need > self.max_blocks_per_seq {
            return Ok(false);
        }
        let have = self.slots[slot_id].blocks.len();
        if have >= need {
            return Ok(true);
        }
        let need_new = need - have;
        if self.free_blocks.len() < need_new {
            let evicted = self.radix.evict(need_new - self.free_blocks.len());
            self.free_blocks.extend(evicted);
        }
        if self.free_blocks.len() < need_new {
            return Ok(false);
        }
        let new_blks: Vec<u32> = (0..need_new).map(|_| self.free_blocks.pop().unwrap()).collect();
        self.slots[slot_id].blocks.extend_from_slice(&new_blks);
        self.backend.set_block_table(slot_id, have, &new_blks)?;
        Ok(true)
    }

    pub fn release_slot(&mut self, slot_id: usize, keep_warm: bool) -> Result<()> {
        {
            let s = &self.slots[slot_id];
            if keep_warm && !s.is_multimodal && s.seq_len >= BLOCK_SIZE && s.seq_len.is_multiple_of(BLOCK_SIZE) {
                self.checkpoint_slot(slot_id)?;
            }
        }
        let s = &mut self.slots[slot_id];
        if s.blocks.len() > s.radix_shared_blocks {
            self.free_blocks.extend_from_slice(&s.blocks[s.radix_shared_blocks..]);
        }
        let node = s.radix_node.take();
        s.radix_shared_blocks = 0;
        s.last_ckpt_tokens = 0;
        s.blocks.clear();
        s.tokens.clear();
        s.seq_len = 0;
        s.is_multimodal = false;
        s.active = false;
        if node.is_some() {
            self.radix.dec_lock(node);
        }
        self.backend.zero_recurrent(slot_id)
    }

    pub fn clear_radix_cache(&mut self) -> usize {
        let freed = self.radix.clear();
        let n = freed.len();
        self.free_blocks.extend(freed);
        n
    }

    pub fn stats(&self) -> Value {
        let active = self.slots.iter().filter(|s| s.active).count();
        json!({
            "max_seqs": self.max_seqs,
            "dn_dtype": self.dn_dtype,
            "active_slots": active,
            "free_slots": self.max_seqs - active,
            "free_blocks": self.free_blocks.len(),
            "total_blocks": self.num_blocks,
            "pool_tokens": self.pool_tokens,
            "used_tokens": (self.num_blocks - self.free_blocks.len()) * BLOCK_SIZE,
            "radix": self.radix.stats(),
        })
    }
}
