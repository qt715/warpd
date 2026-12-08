//! HybridRadixTree V2 + PagedSwarmPool tests with an in-memory checkpoint/device model (CPU only).

use anyhow::Result;
use std::collections::{HashMap, HashSet};
use warpd::scheduler::pool::{PagedSwarmPool, PoolBackend};
use warpd::scheduler::radix::{BLOCK_SIZE, CkptBackend, HybridRadixCache};

/// Recurrent state of each sequence slot is modelled as one fingerprint value.
#[derive(Default)]
struct Mock {
    seq: HashMap<usize, u64>,
    gpu: HashMap<usize, u64>,
    cpu: HashMap<usize, u64>,
    block_tables: HashMap<(usize, usize), u32>,
    log: Vec<&'static str>,
}

impl CkptBackend for Mock {
    fn save_to_gpu(&mut self, g: usize, s: usize) -> Result<()> {
        self.gpu.insert(g, *self.seq.get(&s).unwrap_or(&0));
        self.log.push("save");
        Ok(())
    }
    fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> Result<()> {
        let v = self.gpu.remove(&g).unwrap();
        self.cpu.insert(c, v);
        self.log.push("demote");
        Ok(())
    }
    fn restore_from_gpu(&mut self, g: usize, s: usize) -> Result<()> {
        self.seq.insert(s, self.gpu[&g]);
        self.log.push("restore_gpu");
        Ok(())
    }
    fn restore_from_cpu(&mut self, c: usize, s: usize) -> Result<()> {
        self.seq.insert(s, self.cpu.remove(&c).unwrap());
        self.log.push("restore_cpu");
        Ok(())
    }
    fn promote_from_seq(&mut self, s: usize, g: usize) -> Result<()> {
        self.gpu.insert(g, self.seq[&s]);
        self.log.push("promote");
        Ok(())
    }
}

impl PoolBackend for Mock {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        for (i, &b) in blocks.iter().enumerate() {
            self.block_tables.insert((slot, start + i), b);
        }
        Ok(())
    }
    fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
        self.seq.insert(slot, 0);
        Ok(())
    }
}

fn toks(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| seed * 100_000 + i).collect()
}

#[test]
fn prefix_sharing_and_checkpoint_restore() {
    let mut be = Mock::default();
    let mut rc = HybridRadixCache::new(8, 8);
    let a = toks(1, 48);
    be.seq.insert(0, 0xA);
    let (leaf, canon, dup) = rc.insert_prefix(&a, &[10, 11, 12], 3, 0, 0, &mut be).unwrap();
    assert!(leaf.is_some());
    assert_eq!(canon, vec![10, 11, 12]);
    assert!(dup.is_empty());

    // A longer prompt sharing all 3 pages hits the checkpoint at depth 48.
    let mut prompt = a.clone();
    prompt.extend(toks(9, 5));
    let m = rc.match_prefix(&prompt, 3).expect("prefix hit");
    assert_eq!(m.matched_tokens, 48);
    assert_eq!(m.blocks, vec![10, 11, 12]);
    assert_eq!(rc.node(m.node).lock_ref, 1, "match pins the node");
    assert!(rc.restore_checkpoint(m.node, 5, &mut be).unwrap());
    assert_eq!(be.seq[&5], 0xA);

    // Exactly-cached prompt leaves >= 1 token uncached: no full-depth hit at 48 tokens.
    assert!(rc.match_prefix(&a, 3).is_none());
    // Different loop depth T uses a separate tree.
    assert!(rc.match_prefix(&prompt, 1).is_none());
    rc.dec_lock(Some(m.node));
}

#[test]
fn divergent_insert_splits_edge_and_dedups_blocks() {
    let mut be = Mock::default();
    let mut rc = HybridRadixCache::new(8, 8);
    let a = toks(1, 48);
    be.seq.insert(0, 1);
    rc.insert_prefix(&a, &[10, 11, 12], 3, 0, 0, &mut be).unwrap();
    // B shares 2 pages then diverges; its private copies of the shared pages are duplicates.
    let mut b = a[..32].to_vec();
    b.extend(toks(2, 16));
    be.seq.insert(1, 2);
    let (leaf, canon, dup) = rc.insert_prefix(&b, &[20, 21, 22], 3, 1, 0, &mut be).unwrap();
    assert_eq!(canon, vec![10, 11, 22]);
    assert_eq!(dup, vec![20, 21]);
    let leaf = leaf.unwrap();
    assert_eq!(rc.node(leaf).depth, 48);
    assert_eq!(rc.total_cached_blocks, 4, "10, 11, 12, 22");

    // The split mid node (depth 32) has no checkpoint: a prompt sharing only the 2 pages misses.
    let mut c = a[..32].to_vec();
    c.extend(toks(3, 20));
    assert!(rc.match_prefix(&c, 3).is_none());
    // Both branches are individually resumable.
    let mut pa = a.clone();
    pa.push(7);
    let mut pb = b.clone();
    pb.push(7);
    assert_eq!(rc.match_prefix(&pa, 3).unwrap().blocks, vec![10, 11, 12]);
    assert_eq!(rc.match_prefix(&pb, 3).unwrap().blocks, vec![10, 11, 22]);
    let stats = rc.stats();
    assert_eq!(stats["nodes"], 3);
}

#[test]
fn v2_evicts_dead_checkpoint_leaves_first() {
    let mut be = Mock::default();
    // One hot slot and no warm tier: saving a second checkpoint drops the first (dead leaf).
    let mut rc = HybridRadixCache::new(1, 0);
    let a = toks(1, 32);
    let b = toks(2, 32);
    be.seq.insert(0, 1);
    rc.insert_prefix(&a, &[1, 2], 3, 0, 0, &mut be).unwrap();
    rc.insert_prefix(&b, &[3, 4], 3, 0, 0, &mut be).unwrap();
    // Touch A's path so it is the most recently used leaf.
    let mut pa = a.clone();
    pa.push(0);
    assert!(rc.match_prefix(&pa, 3).is_none(), "A's checkpoint was dropped");
    // Plain LRU would evict B (older); V2 evicts the unresumable A first.
    let freed = rc.evict(1);
    assert_eq!(freed, vec![1, 2]);
    assert_eq!(rc.total_evicted_blocks, 2);
    let freed = rc.evict(1);
    assert_eq!(freed, vec![3, 4]);
    assert_eq!(rc.total_cached_blocks, 0);
}

#[test]
fn lru_order_and_lock_pinning() {
    let mut be = Mock::default();
    let mut rc = HybridRadixCache::new(8, 8);
    let a = toks(1, 16);
    let b = toks(2, 16);
    rc.insert_prefix(&a, &[1], 3, 0, 0, &mut be).unwrap();
    rc.insert_prefix(&b, &[2], 3, 0, 0, &mut be).unwrap();
    let mut pa = a.clone();
    pa.push(0);
    let m = rc.match_prefix(&pa, 3).unwrap(); // pins A and makes it most recent
    assert_eq!(rc.evict(10), vec![2], "pinned A survives; B evicted");
    rc.dec_lock(Some(m.node));
    assert_eq!(rc.evict(10), vec![1]);
    // Parent nodes become evictable once their children are gone.
    let mut be2 = Mock::default();
    let mut rc2 = HybridRadixCache::new(8, 8);
    let x = toks(5, 32);
    let mut y = x[..16].to_vec();
    y.extend(toks(6, 16));
    rc2.insert_prefix(&x, &[1, 2], 3, 0, 0, &mut be2).unwrap();
    rc2.insert_prefix(&y, &[1, 3], 3, 0, 0, &mut be2).unwrap();
    let mut freed = rc2.clear();
    freed.sort();
    assert_eq!(freed, vec![1, 2, 3]);
}

#[test]
fn two_tier_checkpoint_demotion_and_promotion() {
    let mut be = Mock::default();
    let mut rc = HybridRadixCache::new(1, 1);
    let a = toks(1, 16);
    let b = toks(2, 16);
    be.seq.insert(0, 0xA);
    rc.insert_prefix(&a, &[1], 3, 0, 0, &mut be).unwrap();
    be.seq.insert(0, 0xB);
    rc.insert_prefix(&b, &[2], 3, 0, 0, &mut be).unwrap();
    assert_eq!(rc.ckpts.gpu_len(), 1);
    assert_eq!(rc.ckpts.cpu_len(), 1, "A demoted to the warm CPU tier");
    let mut pa = a.clone();
    pa.push(0);
    let m = rc.match_prefix(&pa, 3).unwrap();
    assert!(rc.restore_checkpoint(m.node, 3, &mut be).unwrap());
    assert_eq!(be.seq[&3], 0xA);
    assert_eq!(rc.ckpts.cpu_hits, 1);
    assert_eq!(rc.ckpts.gpu_len(), 1);
    assert_eq!(rc.ckpts.cpu_len(), 1, "B demoted while A was promoted back to GPU");
    let mut pb = b.clone();
    pb.push(0);
    let mb = rc.match_prefix(&pb, 3).unwrap();
    assert!(rc.restore_checkpoint(mb.node, 4, &mut be).unwrap());
    assert_eq!(be.seq[&4], 0xB);
    assert_eq!(rc.ckpts.cpu_hits, 2);
    assert!(be.log.contains(&"promote") && be.log.contains(&"demote"));
}

fn assert_block_invariant(pool: &PagedSwarmPool<Mock>) {
    // Every physical block is in exactly one of: free list, a slot's private suffix, the radix tree.
    let mut seen = HashSet::new();
    for &b in &pool.free_blocks {
        assert!(seen.insert(b), "block {b} duplicated in free list");
    }
    let mut tree_blocks = 0;
    for s in pool.slots.iter().filter(|s| s.active) {
        for &b in &s.blocks[s.radix_shared_blocks..] {
            assert!(seen.insert(b), "private block {b} also free/shared");
        }
    }
    tree_blocks += pool.radix.total_cached_blocks;
    assert_eq!(seen.len() + tree_blocks, pool.num_blocks, "blocks leaked or double counted");
}

#[test]
fn pool_reuses_prefix_across_turns_and_evicts_under_pressure() {
    let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 4, 4);
    assert_eq!(pool.num_blocks, 64);
    // Turn 1: 40-token prompt + 8 decoded tokens = 48 tokens (3 pages), released warm.
    let prompt1 = toks(1, 40);
    let (slot, matched) = pool.acquire_slot(&prompt1, 3, false).unwrap().unwrap();
    assert_eq!(matched, 0);
    assert!(pool.ensure_blocks(slot, 48).unwrap());
    pool.backend.seq.insert(slot, 0x1234);
    let s = &mut pool.slots[slot];
    s.tokens = toks(1, 48);
    s.seq_len = 48;
    assert_block_invariant(&pool);
    pool.release_slot(slot, true).unwrap();
    assert_eq!(pool.radix.total_cached_blocks, 3);
    assert_eq!(pool.backend.seq[&slot], 0, "released slot state is zeroed");
    assert_block_invariant(&pool);

    // Turn 2 extends the same conversation: 3 pages are reused, state restored.
    let mut prompt2 = toks(1, 48);
    prompt2.extend(toks(7, 30));
    let (slot2, matched2) = pool.acquire_slot(&prompt2, 3, false).unwrap().unwrap();
    assert_eq!(matched2, 48);
    assert_eq!(pool.backend.seq[&slot2], 0x1234);
    assert_eq!(pool.slots[slot2].radix_shared_blocks, 3);
    let shared: Vec<u32> = (0..3).map(|i| pool.backend.block_tables[&(slot2, i)]).collect();
    assert_eq!(shared, pool.slots[slot2].blocks);
    assert!(pool.ensure_blocks(slot2, 78).unwrap());
    assert_block_invariant(&pool);

    // Pressure: a second sequence needing every remaining block forces radix eviction of
    // unpinned leaves only (slot2 pins the shared prefix).
    let other = toks(3, 20);
    let (slot3, _) = pool.acquire_slot(&other, 3, false).unwrap().unwrap();
    let free_now = pool.free_blocks.len();
    assert!(pool.ensure_blocks(slot3, free_now * BLOCK_SIZE).unwrap());
    assert!(!pool.ensure_blocks(slot3, (free_now + 1) * BLOCK_SIZE).unwrap(), "pinned prefix must not be evicted");
    assert_block_invariant(&pool);
    pool.release_slot(slot3, false).unwrap();
    pool.release_slot(slot2, false).unwrap();
    assert_block_invariant(&pool);
    assert!(!pool.has_available_slot() || pool.slots.iter().all(|s| !s.active));
    let stats = pool.stats();
    assert_eq!(stats["active_slots"], 0);
    assert!(stats["radix"]["prefix_matches"].as_u64().unwrap() >= 1);
}

#[test]
fn periodic_checkpoints_keep_canonical_blocks() {
    let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 4, 4);
    let (slot, _) = pool.acquire_slot(&toks(4, 100), 3, false).unwrap().unwrap();
    assert!(pool.ensure_blocks(slot, 96).unwrap());
    let s = &mut pool.slots[slot];
    s.tokens = toks(4, 64);
    s.seq_len = 64;
    pool.checkpoint_slot(slot).unwrap();
    assert_eq!(pool.slots[slot].radix_shared_blocks, 4);
    let s = &mut pool.slots[slot];
    s.tokens = toks(4, 96);
    s.seq_len = 96;
    pool.checkpoint_slot(slot).unwrap();
    assert_eq!(pool.slots[slot].radix_shared_blocks, 6);
    assert_eq!(pool.radix.total_cached_blocks, 6);
    assert_block_invariant(&pool);
    pool.release_slot(slot, true).unwrap();
    assert_block_invariant(&pool);
    assert_eq!(pool.radix.ckpts.stores, 2);
}
