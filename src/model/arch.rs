//! Hua-4B looped hybrid architecture description + CPU-only bundle validation.
//!
//! The CUDA kernels in `warp_kernels.cu` hard-code the Qwen3.5-4B geometry (head_dim 256,
//! 16 Q / 4 KV heads, Gated-DeltaNet 16K/32V heads x 128, conv dim 8192, in_proj_all 12352),
//! so every constant below is checked against `warp_meta.json` and the tensor headers.

use super::bundle::{Bundle, SafetensorsFile};
use anyhow::{Result, bail};
use safetensors::Dtype;

pub const HEAD_DIM: usize = 256;
pub const NUM_Q_HEADS: usize = 16;
pub const NUM_KV_HEADS: usize = 4;
pub const ROTARY_DIM: usize = 64;
pub const QKV_FA_DIM: usize = NUM_Q_HEADS * HEAD_DIM * 2 + 2 * NUM_KV_HEADS * HEAD_DIM; // 10240
pub const ATTN_OUT_DIM: usize = NUM_Q_HEADS * HEAD_DIM; // 4096
pub const DN_CONV_DIM: usize = 8192; // q(2048) + k(2048) + v(4096)
pub const DN_IN_PROJ_DIM: usize = 12352; // conv(8192) + z(4096) + a(32) + b(32)
pub const DN_HEADS: usize = 32;
pub const DN_HEAD_DIM: usize = 128;
pub const DN_GN_DIM: usize = DN_HEADS * DN_HEAD_DIM; // 4096
pub const CONV_K: usize = 4;
pub const W4_GROUP: usize = 128;
pub const KV_BLOCK: usize = 16;
pub const QSA_IDX_DIM: usize = 64;
pub const QSA_IDX_HEADS: usize = 4;
pub const QSA_LORA_RANK: usize = 16;
pub const NCM_CODE_DIM: usize = 256;
pub const NCM_NUM_CODES: usize = 512;
pub const LOOP_TABLE: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    Linear,
    Full,
}

#[derive(Debug, Clone)]
pub struct ArchConfig {
    pub hidden: usize,
    pub inter: usize,
    pub num_layers: usize,
    pub vocab: usize,
    pub eps: f32,
    pub layer_types: Vec<LayerType>,
    pub core_start: usize,
    pub core_end: usize,
    pub max_loops: usize,
    pub full_attn_map: Vec<Option<usize>>,
    pub num_full_slots: usize,
    dn_map: Vec<Vec<usize>>,
    pub num_dn_slots: usize,
    pub overrefusal_layers: Vec<usize>,
    pub overrefusal_strength: f32,
    pub rope_theta: f64,
    pub eos_token_id: u32,
}

impl ArchConfig {
    /// `max_loops` sizes the isolated per-loop DeltaNet slots (`WarpSharedKVCache.dn_map`).
    pub fn from_bundle(bundle: &Bundle, max_loops: usize) -> Result<Self> {
        let m = &bundle.meta;
        if m.head_dim != HEAD_DIM || m.num_attention_heads != NUM_Q_HEADS || m.num_key_value_heads != NUM_KV_HEADS {
            bail!("unsupported attention geometry (kernels require 16Q/4KV x 256)");
        }
        if m.linear_num_key_heads * m.linear_key_head_dim * 2 + m.linear_num_value_heads * m.linear_value_head_dim != DN_CONV_DIM
            || m.linear_num_value_heads != DN_HEADS
            || m.linear_conv_kernel_dim != CONV_K
        {
            bail!("unsupported Gated-DeltaNet geometry");
        }
        if (m.head_dim as f64 * m.partial_rotary_factor) as usize != ROTARY_DIM {
            bail!("unsupported partial rotary dim");
        }
        let emb = bundle.weights.entry("embed_tokens.weight").ok_or_else(|| anyhow::anyhow!("missing embed_tokens.weight"))?;
        let vocab = emb.shape[0];
        let layer_types: Vec<LayerType> = m
            .layer_types
            .iter()
            .map(|t| match t.as_str() {
                "linear_attention" => Ok(LayerType::Linear),
                "full_attention" => Ok(LayerType::Full),
                other => bail!("unknown layer type {other}"),
            })
            .collect::<Result<_>>()?;
        if layer_types.len() != m.num_layers {
            bail!("layer_types length mismatch");
        }
        let max_loops = max_loops.max(1);
        let mut full_attn_map = vec![None; m.num_layers];
        let mut nf = 0;
        let mut dn_map = vec![Vec::new(); m.num_layers];
        let mut nd = 0;
        for (i, lt) in layer_types.iter().enumerate() {
            match lt {
                LayerType::Full => {
                    full_attn_map[i] = Some(nf);
                    nf += 1;
                }
                LayerType::Linear => {
                    let n = if (m.core_start..m.core_end).contains(&i) { max_loops } else { 1 };
                    for _ in 0..n {
                        dn_map[i].push(nd);
                        nd += 1;
                    }
                }
            }
        }
        Ok(Self {
            hidden: m.hidden_size,
            inter: m.intermediate_size,
            num_layers: m.num_layers,
            vocab,
            eps: m.rms_norm_eps,
            layer_types,
            core_start: m.core_start,
            core_end: m.core_end,
            max_loops,
            full_attn_map,
            num_full_slots: nf,
            dn_map,
            num_dn_slots: nd,
            overrefusal_layers: m.overrefusal_layers.clone(),
            overrefusal_strength: m.overrefusal_strength,
            rope_theta: m.rope_theta,
            eos_token_id: m.eos_token_id,
        })
    }

    #[inline]
    pub fn is_core(&self, layer: usize) -> bool {
        (self.core_start..self.core_end).contains(&layer)
    }

    /// DeltaNet state slot for `(layer, loop_idx)` (`dn_map[(l, lp if core else 0)]`).
    #[inline]
    pub fn dn_slot(&self, layer: usize, loop_idx: usize) -> usize {
        let lp = if self.is_core(layer) { loop_idx } else { 0 };
        self.dn_map[layer][lp]
    }

    /// RoPE inverse frequencies (32 values for rotary_dim 64), matching
    /// `1.0 / (theta ** (torch.arange(0, 64, 2, dtype=float32) / 64.0))` in fp32.
    pub fn inv_freq(&self) -> Vec<f32> {
        let theta = self.rope_theta as f32;
        (0..ROTARY_DIM / 2).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / ROTARY_DIM as f32)).collect()
    }
}

/// Deterministic Rademacher signs (`warp_engine.kvarn_kv.make_rademacher_signs(256, seed=202604)`).
pub fn rademacher_signs(dim: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if state & 1 == 1 { 1.0 } else { -1.0 }
        })
        .collect()
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct BundleReport {
    pub num_tensors: usize,
    pub weight_bytes: usize,
    pub vocab: usize,
    pub hidden: usize,
    pub inter: usize,
    pub num_layers: usize,
    pub num_linear_layers: usize,
    pub num_full_layers: usize,
    pub num_dn_slots: usize,
    pub qsa_layers: Vec<usize>,
    pub qsa_block_size: usize,
    pub qsa_sink_tokens: usize,
    pub qsa_local_tokens: usize,
    pub ncm_scales: usize,
    pub ncm_has_thought_controller: bool,
    pub overrefusal_layers: Vec<usize>,
}

fn expect(f: &SafetensorsFile, name: &str, dtype: Dtype, shape: &[usize]) -> Result<()> {
    f.get(name)?.expect(dtype, shape)
}

fn expect_w4(f: &SafetensorsFile, name: &str, n: usize, k: usize) -> Result<()> {
    if !k.is_multiple_of(W4_GROUP) {
        bail!("{name}: K={k} not a multiple of the W4A16 group size");
    }
    expect(f, name, Dtype::U8, &[n, k / 2])?;
    expect(f, &format!("{name}.scale"), Dtype::BF16, &[n, k / W4_GROUP])
}

/// Validate every tensor the native runtime consumes (dtype + shape), CPU only.
pub fn validate_bundle(bundle: &Bundle, cfg: &ArchConfig) -> Result<BundleReport> {
    let w = &bundle.weights;
    let d = cfg.hidden;
    let i = cfg.inter;
    expect(w, "embed_tokens.weight", Dtype::BF16, &[cfg.vocab, d])?;
    expect(w, "norm.weight", Dtype::F32, &[d])?;
    expect(w, "loop_step_embed.weight", Dtype::BF16, &[LOOP_TABLE, d])?;
    expect(w, "shared_kv_gates", Dtype::F32, &[LOOP_TABLE])?;
    expect(w, "loop_attn_res.depth_norm.weight", Dtype::F32, &[d])?;
    expect(w, "loop_attn_res.depth_norm.bias", Dtype::F32, &[d])?;
    expect(w, "loop_attn_res.loop_queries", Dtype::F32, &[LOOP_TABLE, d])?;
    expect(w, "loop_attn_res.loop_depth_bias", Dtype::F32, &[LOOP_TABLE, LOOP_TABLE])?;
    expect(w, "loop_attn_res.coda_query", Dtype::F32, &[d])?;
    expect(w, "loop_attn_res.coda_depth_bias", Dtype::F32, &[LOOP_TABLE])?;
    expect(w, "wsp_adapter.down", Dtype::F32, &[d, 4])?;
    expect(w, "wsp_adapter.up", Dtype::F32, &[4, d])?;
    let n_or = cfg.overrefusal_layers.len();
    expect(w, "overrefusal_proj.proj_directions", Dtype::F32, &[n_or, d])?;
    expect(w, "overrefusal_proj.enabled_mask", Dtype::BOOL, &[n_or])?;
    if cfg.max_loops + 1 > LOOP_TABLE {
        bail!("max_loops {} exceeds the 6-entry loop tables", cfg.max_loops);
    }

    let mut n_lin = 0;
    let mut n_full = 0;
    for (l, lt) in cfg.layer_types.iter().enumerate() {
        let p = format!("layers.{l}");
        expect(w, &format!("{p}.input_layernorm.weight"), Dtype::F32, &[d])?;
        expect(w, &format!("{p}.post_attention_layernorm.weight"), Dtype::F32, &[d])?;
        expect_w4(w, &format!("{p}.mlp.gate_up_proj.weight"), 2 * i, d)?;
        expect_w4(w, &format!("{p}.mlp.down_proj.weight"), d, i)?;
        match lt {
            LayerType::Linear => {
                n_lin += 1;
                expect_w4(w, &format!("{p}.linear_attn.in_proj_all.weight"), DN_IN_PROJ_DIM, d)?;
                expect_w4(w, &format!("{p}.linear_attn.out_proj.weight"), d, DN_GN_DIM)?;
                expect(w, &format!("{p}.linear_attn.conv1d.weight"), Dtype::BF16, &[DN_CONV_DIM, CONV_K])?;
                for t in ["A_log", "beta_bias", "dt_bias"] {
                    expect(w, &format!("{p}.linear_attn.{t}"), Dtype::F32, &[DN_HEADS])?;
                }
                expect(w, &format!("{p}.linear_attn.norm.weight"), Dtype::F32, &[DN_HEAD_DIM])?;
            }
            LayerType::Full => {
                n_full += 1;
                expect_w4(w, &format!("{p}.self_attn.qkv_proj.weight"), QKV_FA_DIM, d)?;
                expect_w4(w, &format!("{p}.self_attn.o_proj.weight"), d, ATTN_OUT_DIM)?;
                expect(w, &format!("{p}.self_attn.q_norm.weight"), Dtype::F32, &[HEAD_DIM])?;
                expect(w, &format!("{p}.self_attn.k_norm.weight"), Dtype::F32, &[HEAD_DIM])?;
            }
        }
    }

    let mut qsa_layers = Vec::new();
    let (mut qsa_bs, mut qsa_sink, mut qsa_local) = (4usize, 64usize, 128usize);
    if let Some(q) = &bundle.qsa {
        let md = |k: &str, def: usize| q.metadata.get(k).and_then(|v| v.parse().ok()).unwrap_or(def);
        qsa_bs = md("block_size", 4);
        qsa_sink = md("sink_tokens", 64);
        qsa_local = md("local_tokens", 128);
        for (l, f) in cfg.full_attn_map.iter().enumerate() {
            if f.is_none() || !q.contains(&format!("{l}.w_q_idx")) {
                continue;
            }
            let p = format!("{l}.");
            expect(q, &format!("{p}w_q_idx"), Dtype::BF16, &[QSA_IDX_HEADS * QSA_IDX_DIM, d])?;
            expect(q, &format!("{p}w_k_idx"), Dtype::BF16, &[QSA_IDX_DIM, d])?;
            expect(q, &format!("{p}w_head_w"), Dtype::BF16, &[QSA_IDX_HEADS, d])?;
            expect(q, &format!("{p}b_head_w"), Dtype::F32, &[QSA_IDX_HEADS])?;
            expect(q, &format!("{p}q_idx_norm"), Dtype::BF16, &[QSA_IDX_DIM])?;
            expect(q, &format!("{p}k_idx_norm"), Dtype::BF16, &[QSA_IDX_DIM])?;
            expect(q, &format!("{p}q_pool"), Dtype::F32, &[QSA_IDX_DIM])?;
            expect(q, &format!("{p}q_lora_A"), Dtype::BF16, &[QSA_LORA_RANK, d])?;
            expect(q, &format!("{p}q_lora_B"), Dtype::BF16, &[NUM_Q_HEADS * HEAD_DIM * 2, QSA_LORA_RANK])?;
            expect(q, &format!("{p}o_lora_A"), Dtype::BF16, &[QSA_LORA_RANK, ATTN_OUT_DIM])?;
            expect(q, &format!("{p}o_lora_B"), Dtype::BF16, &[d, QSA_LORA_RANK])?;
            qsa_layers.push(l);
        }
    }

    let (mut ncm_scales, mut ncm_thought) = (0, false);
    if let Some(n) = &bundle.ncm {
        while n.contains(&format!("pyramid.scales.{ncm_scales}.codebook")) {
            let p = format!("pyramid.scales.{ncm_scales}");
            expect(n, &format!("{p}.codebook"), Dtype::BF16, &[NCM_NUM_CODES, NCM_CODE_DIM])?;
            expect(n, &format!("{p}.enc.weight"), Dtype::BF16, &[NCM_CODE_DIM, d])?;
            expect(n, &format!("{p}.dec.weight"), Dtype::BF16, &[d, NCM_CODE_DIM])?;
            expect(n, &format!("{p}.gate"), Dtype::BF16, &[1])?;
            expect(n, &format!("{p}.in_norm.weight"), Dtype::BF16, &[d])?;
            expect(n, &format!("{p}.in_norm.bias"), Dtype::BF16, &[d])?;
            ncm_scales += 1;
        }
        ncm_thought = n.contains("thought.bot_embed");
    }

    Ok(BundleReport {
        num_tensors: w.len(),
        weight_bytes: w.total_bytes(),
        vocab: cfg.vocab,
        hidden: d,
        inter: i,
        num_layers: cfg.num_layers,
        num_linear_layers: n_lin,
        num_full_layers: n_full,
        num_dn_slots: cfg.num_dn_slots,
        qsa_layers,
        qsa_block_size: qsa_bs,
        qsa_sink_tokens: qsa_sink,
        qsa_local_tokens: qsa_local,
        ncm_scales,
        ncm_has_thought_controller: ncm_thought,
        overrefusal_layers: cfg.overrefusal_layers.clone(),
    })
}
