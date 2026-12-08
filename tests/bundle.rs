//! CPU-only mmap inspection of a WARP bundle (`WARPD_BUNDLE_DIR` or `./bundle`, zero CUDA allocations).

mod common;

use safetensors::Dtype;
use warpd::model::arch::{ArchConfig, DN_IN_PROJ_DIM, LayerType, QKV_FA_DIM, rademacher_signs, validate_bundle};
use warpd::model::bundle::Bundle;

fn bundle() -> Option<Bundle> {
    let dir = common::bundle_dir()?;
    Some(Bundle::open(dir).expect("open bundle"))
}

#[test]
fn meta_and_architecture() {
    let Some(b) = bundle() else { eprintln!("skipping: set WARPD_BUNDLE_DIR to run bundle tests"); return; };
    let m = &b.meta;
    assert_eq!((m.hidden_size, m.intermediate_size, m.num_layers), (2560, 9216, 32));
    assert_eq!((m.core_start, m.core_end, m.default_loops, m.max_loops), (8, 24, 3, 5));
    assert_eq!(m.overrefusal_layers, vec![12, 16, 20]);
    assert!((m.overrefusal_strength - 0.85).abs() < 1e-6);
    assert_eq!(m.eos_token_id, 248044);
    let cfg = ArchConfig::from_bundle(&b, 3).unwrap();
    assert_eq!(cfg.vocab, 248320);
    assert_eq!(cfg.num_full_slots, 8);
    assert_eq!(cfg.num_dn_slots, 48, "6 prelude + 6 coda + 12 core x 3 loops");
    assert_eq!(cfg.full_attn_map[3], Some(0));
    assert_eq!(cfg.full_attn_map[31], Some(7));
    assert_eq!(cfg.layer_types.iter().filter(|t| **t == LayerType::Full).count(), 8);
    // dn_map ordering identical to WarpSharedKVCache: prelude 0,1,2,4,5,6 then core loops.
    assert_eq!(cfg.dn_slot(0, 2), 0, "non-core layers ignore the loop index");
    assert_eq!(cfg.dn_slot(6, 0), 5);
    assert_eq!(cfg.dn_slot(8, 0), 6);
    assert_eq!(cfg.dn_slot(8, 2), 8);
    assert_eq!(cfg.dn_slot(9, 0), 9);
    assert_eq!(cfg.dn_slot(24, 0), 42);
    assert_eq!(cfg.dn_slot(30, 0), 47);
    let cfg5 = ArchConfig::from_bundle(&b, 5).unwrap();
    assert_eq!(cfg5.num_dn_slots, 72);
}

#[test]
fn safetensors_headers_and_shapes() {
    let Some(b) = bundle() else { eprintln!("skipping: set WARPD_BUNDLE_DIR to run bundle tests"); return; };
    let w = &b.weights;
    assert_eq!(w.len(), 540);
    let e = w.entry("embed_tokens.weight").unwrap();
    assert_eq!((e.dtype, e.shape.clone()), (Dtype::BF16, vec![248320, 2560]));
    let ip = w.get("layers.0.linear_attn.in_proj_all.weight").unwrap();
    assert_eq!((ip.dtype, ip.shape), (Dtype::U8, &[DN_IN_PROJ_DIM, 1280][..]));
    let sc = w.get("layers.0.linear_attn.in_proj_all.weight.scale").unwrap();
    assert_eq!((sc.dtype, sc.shape), (Dtype::BF16, &[DN_IN_PROJ_DIM, 20][..]));
    let qkv = w.get("layers.3.self_attn.qkv_proj.weight").unwrap();
    assert_eq!(qkv.shape, &[QKV_FA_DIM, 1280][..]);
    assert_eq!(w.get("layers.0.mlp.down_proj.weight.scale").unwrap().shape, &[2560, 72][..]);
    // Zero-copy views decode the small fp32 / bool tensors exactly.
    let gates = w.get("shared_kv_gates").unwrap().to_f32_vec().unwrap();
    assert_eq!(gates.len(), 6);
    assert_eq!(gates[0], -3.0);
    assert!(gates.iter().all(|g| (-3.01..=-2.99).contains(g)));
    assert_eq!(w.get("overrefusal_proj.enabled_mask").unwrap().to_bool_vec().unwrap(), vec![true, true, true]);
    let wsp = w.get("wsp_adapter.down").unwrap().to_f32_vec().unwrap();
    assert!(wsp.iter().all(|x| *x == 0.0), "WSP adapter is inactive in this bundle");
    let ldb = w.get("loop_attn_res.loop_depth_bias").unwrap().to_f32_vec().unwrap();
    assert_eq!(ldb[0], 3.0);
    // Packed W4 rows are K/2 bytes; scale groups are K/128.
    let gu = w.entry("layers.5.mlp.gate_up_proj.weight").unwrap();
    assert_eq!(gu.shape, vec![18432, 1280]);
    assert_eq!(gu.end - gu.start, 18432 * 1280);
}

#[test]
fn qsa_and_ncm_sidecars() {
    let Some(b) = bundle() else { eprintln!("skipping: set WARPD_BUNDLE_DIR to run bundle tests"); return; };
    let q = b.qsa.as_ref().expect("warp_qsa.safetensors");
    assert_eq!(q.metadata.get("block_size").map(String::as_str), Some("4"));
    assert_eq!(q.metadata.get("sink_tokens").map(String::as_str), Some("64"));
    assert_eq!(q.metadata.get("local_tokens").map(String::as_str), Some("128"));
    assert_eq!(q.get("11.q_lora_B").unwrap().shape, &[8192, 16][..]);
    let n = b.ncm.as_ref().expect("warp_ncm_pyramid.safetensors");
    let g0 = n.get("pyramid.scales.0.gate").unwrap().to_f32_vec().unwrap()[0];
    assert!(g0 > 0.0 && g0 < 0.01, "NCM gate is non-zero => pyramid active in the looped core");
    let cfg = ArchConfig::from_bundle(&b, 3).unwrap();
    let rep = validate_bundle(&b, &cfg).unwrap();
    assert_eq!(rep.qsa_layers, vec![3, 7, 11, 15, 19, 23, 27, 31]);
    assert_eq!(rep.ncm_scales, 3);
    assert!(rep.ncm_has_thought_controller);
    assert_eq!((rep.num_linear_layers, rep.num_full_layers), (24, 8));
    assert!(rep.weight_bytes > 4_000_000_000);
}

#[test]
fn rope_and_turboquant_constants_match_python() {
    let g = common::golden();
    let Some(b) = bundle() else { eprintln!("skipping: set WARPD_BUNDLE_DIR to run bundle tests"); return; };
    let cfg = ArchConfig::from_bundle(&b, 3).unwrap();
    let inv = cfg.inv_freq();
    for (i, w) in g["rope"]["inv_freq"].as_array().unwrap().iter().enumerate() {
        let w = w.as_f64().unwrap() as f32;
        let ulp = (inv[i] - w).abs() / w;
        assert!(ulp < 4e-7, "inv_freq[{i}] {} vs {w}", inv[i]);
    }
    let signs = rademacher_signs(256, 202604);
    let want: Vec<f32> = g["rope"]["q4_signs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    assert_eq!(signs, want);
}
