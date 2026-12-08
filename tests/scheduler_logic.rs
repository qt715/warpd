//! CPU-only checks of batcher/engine host-side policies (no CUDA calls).

use warpd::model::engine::qsa_cap_for_pos;
use warpd::scheduler::batcher::hit_periodic_loop;
use warpd::scheduler::pool::ckpt_interval_for;

#[test]
fn periodic_tail_circuit_breaker() {
    // 3 verbatim repeats of a 16-token period at a length that is a multiple of 8 (>= 48).
    let period: Vec<u32> = (100..116).collect();
    let mut g: Vec<u32> = (0..16).collect();
    for _ in 0..3 {
        g.extend_from_slice(&period);
    }
    assert_eq!(g.len(), 64);
    assert!(hit_periodic_loop(&g));
    // Only checked on multiples of 8.
    let mut g2 = g.clone();
    g2.push(1);
    assert!(!hit_periodic_loop(&g2));
    // Two repeats are not enough.
    let mut g3: Vec<u32> = (0..32).collect();
    g3.extend_from_slice(&period);
    g3.extend_from_slice(&period);
    assert_eq!(g3.len(), 64);
    assert!(!hit_periodic_loop(&g3));
}

#[test]
fn qsa_capacity_buckets() {
    let k_sel = 16 + 33 + 256;
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 2047), 0, "dense below qsa_min_ctx");
    assert_eq!(qsa_cap_for_pos(false, 2048, k_sel, 100_000), 0, "disabled");
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 2048), 1024);
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 4092), 1024);
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 4096), 4096);
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 65_532), 16384);
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 262_143), 65536);
    assert_eq!(qsa_cap_for_pos(true, 2048, k_sel, 300_000), 77824);
}

#[test]
fn radix_checkpoint_interval() {
    assert_eq!(ckpt_interval_for(512), 512);
    assert_eq!(ckpt_interval_for(4096), 512);
    assert_eq!(ckpt_interval_for(4112), 2048);
}
