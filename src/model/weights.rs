//! Device-resident Hua-4B weights uploaded from the memory-mapped bundle (W4A16 group-128
//! packed weights + BF16 scales, FP32 norms, BF16 embedding / tied LM head, LoopAttnRes,
//! shared-KV MELT gates, overrefusal directions, QSA sidecar, NCM concept pyramid).

use super::arch::*;
use super::bundle::{Bundle, SafetensorsFile, TensorRef};
use crate::cuda::ffi::warpd_rope_inv_freq;
use crate::cuda::runtime::{DeviceBuffer, Stream};
use anyhow::{Result, bail};
use half::bf16;

pub struct W4Linear {
    pub w: DeviceBuffer,
    pub s: DeviceBuffer,
    pub n: usize,
    pub k: usize,
}

pub struct LinearAttnWeights {
    pub in_proj: W4Linear,
    pub out_proj: W4Linear,
    pub conv_w: DeviceBuffer,
    pub beta_bias: DeviceBuffer,
    pub a_log: DeviceBuffer,
    pub dt_bias: DeviceBuffer,
    pub gn_w: DeviceBuffer,
}

pub struct QsaWeights {
    pub w_q_idx: DeviceBuffer,
    pub w_k_idx: DeviceBuffer,
    pub w_head_w: DeviceBuffer,
    pub b_head_w: DeviceBuffer,
    pub q_idx_norm: DeviceBuffer,
    pub k_idx_norm: DeviceBuffer,
    pub q_pool: DeviceBuffer,
    pub q_lora_a: DeviceBuffer,
    pub q_lora_b: DeviceBuffer,
    pub o_lora_a: DeviceBuffer,
    pub o_lora_b: DeviceBuffer,
}

pub struct FullAttnWeights {
    pub qkv: W4Linear,
    pub o_proj: W4Linear,
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
    pub f_slot: usize,
    pub qsa: Option<QsaWeights>,
}

pub enum Mixer {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

pub struct LayerWeights {
    pub in_norm: DeviceBuffer,
    pub post_norm: DeviceBuffer,
    pub gate_up: W4Linear,
    pub down: W4Linear,
    pub mixer: Mixer,
    /// Overrefusal projection direction (fp32 [D]) when this layer is enabled.
    pub overrefusal_dir: Option<DeviceBuffer>,
}

pub struct NcmScaleWeights {
    pub ln_w: DeviceBuffer,
    pub ln_b: DeviceBuffer,
    pub enc: DeviceBuffer,
    pub codebook: DeviceBuffer,
    pub cb_norm: DeviceBuffer,
    pub dec: DeviceBuffer,
    pub gate_tanh: f32,
}

pub struct LoopAttnResWeights {
    pub ln_w: DeviceBuffer,
    pub ln_b: DeviceBuffer,
    pub loop_q: DeviceBuffer,
    pub loop_b: DeviceBuffer,
    pub coda_q: DeviceBuffer,
    pub coda_b: DeviceBuffer,
}

pub struct ModelWeights {
    pub embed: DeviceBuffer,
    pub final_norm: DeviceBuffer,
    pub loop_step_embed: DeviceBuffer,
    pub shared_kv_gates: Vec<f32>,
    pub attn_res: LoopAttnResWeights,
    pub wsp: Option<(DeviceBuffer, DeviceBuffer)>,
    pub layers: Vec<LayerWeights>,
    pub ncm: Vec<NcmScaleWeights>,
    pub inv_freq: DeviceBuffer,
    pub q4_signs: DeviceBuffer,
    pub qsa_enabled: bool,
    pub qsa_block_size: usize,
    pub qsa_sink_tokens: usize,
    pub qsa_local_tokens: usize,
    pub uploaded_bytes: usize,
}

struct Uploader<'a> {
    f: &'a SafetensorsFile,
    bytes: usize,
}

impl Uploader<'_> {
    fn raw(&mut self, name: &str) -> Result<DeviceBuffer> {
        let t = self.f.get(name)?;
        self.bytes += t.bytes.len();
        DeviceBuffer::from_slice(t.bytes)
    }
    fn f32(&mut self, name: &str) -> Result<DeviceBuffer> {
        let v = self.f.get(name)?.to_f32_vec()?;
        self.bytes += v.len() * 4;
        DeviceBuffer::from_slice(&v)
    }
    fn bf16(&mut self, name: &str) -> Result<DeviceBuffer> {
        let v = self.f.get(name)?.to_bf16_bits()?;
        self.bytes += v.len() * 2;
        DeviceBuffer::from_slice(&v)
    }
    fn w4(&mut self, name: &str) -> Result<W4Linear> {
        let t: TensorRef = self.f.get(name)?;
        let (n, k2) = (t.shape[0], t.shape[1]);
        Ok(W4Linear { w: self.raw(name)?, s: self.raw(&format!("{name}.scale"))?, n, k: k2 * 2 })
    }
}

fn f32_tensor(f: &SafetensorsFile, name: &str) -> Result<Vec<f32>> {
    f.get(name)?.to_f32_vec()
}

impl ModelWeights {
    pub fn upload(bundle: &Bundle, cfg: &ArchConfig, enable_ncm: bool, stream: &Stream) -> Result<Self> {
        let mut up = Uploader { f: &bundle.weights, bytes: 0 };
        let d = cfg.hidden;
        let embed = up.raw("embed_tokens.weight")?;
        let final_norm = up.f32("norm.weight")?;
        let loop_step_embed = up.bf16("loop_step_embed.weight")?;
        // Python: torch.sigmoid(raw["shared_kv_gates"].float()).tolist() -> python floats -> fp32 kernel arg.
        let shared_kv_gates: Vec<f32> =
            f32_tensor(&bundle.weights, "shared_kv_gates")?.into_iter().map(|g| (1.0f64 / (1.0 + (-(g as f64)).exp())) as f32).collect();
        let attn_res = LoopAttnResWeights {
            ln_w: up.f32("loop_attn_res.depth_norm.weight")?,
            ln_b: up.f32("loop_attn_res.depth_norm.bias")?,
            loop_q: up.f32("loop_attn_res.loop_queries")?,
            loop_b: up.f32("loop_attn_res.loop_depth_bias")?,
            coda_q: up.f32("loop_attn_res.coda_query")?,
            coda_b: up.f32("loop_attn_res.coda_depth_bias")?,
        };
        let wsp_down = f32_tensor(&bundle.weights, "wsp_adapter.down")?;
        let wsp_up = f32_tensor(&bundle.weights, "wsp_adapter.up")?;
        let wsp_active = wsp_down.iter().any(|&x| x != 0.0) || wsp_up.iter().any(|&x| x != 0.0);
        let wsp = if wsp_active {
            let to_bf = |v: &[f32]| v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect::<Vec<u16>>();
            Some((DeviceBuffer::from_slice(&to_bf(&wsp_down))?, DeviceBuffer::from_slice(&to_bf(&wsp_up))?))
        } else {
            None
        };

        let dirs = f32_tensor(&bundle.weights, "overrefusal_proj.proj_directions")?;
        let mask = bundle.weights.get("overrefusal_proj.enabled_mask")?.to_bool_vec()?;

        let qsa_file = bundle.qsa.as_ref();
        let (mut qsa_bs, mut qsa_sink, mut qsa_local) = (4usize, 64usize, 128usize);
        if let Some(q) = qsa_file {
            let md = |k: &str, def: usize| q.metadata.get(k).and_then(|v| v.parse().ok()).unwrap_or(def);
            qsa_bs = md("block_size", 4);
            qsa_sink = md("sink_tokens", 64);
            qsa_local = md("local_tokens", 128);
        }
        let qsa_complete = qsa_file.is_some_and(|q| {
            cfg.full_attn_map.iter().enumerate().filter(|(_, f)| f.is_some()).all(|(l, _)| q.contains(&format!("{l}.w_q_idx")))
        });

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for (l, lt) in cfg.layer_types.iter().enumerate() {
            let p = format!("layers.{l}");
            let mixer = match lt {
                LayerType::Linear => Mixer::Linear(LinearAttnWeights {
                    in_proj: up.w4(&format!("{p}.linear_attn.in_proj_all.weight"))?,
                    out_proj: up.w4(&format!("{p}.linear_attn.out_proj.weight"))?,
                    conv_w: up.raw(&format!("{p}.linear_attn.conv1d.weight"))?,
                    beta_bias: up.f32(&format!("{p}.linear_attn.beta_bias"))?,
                    a_log: up.f32(&format!("{p}.linear_attn.A_log"))?,
                    dt_bias: up.f32(&format!("{p}.linear_attn.dt_bias"))?,
                    gn_w: up.f32(&format!("{p}.linear_attn.norm.weight"))?,
                }),
                LayerType::Full => {
                    let qsa = match qsa_file.filter(|_| qsa_complete) {
                        Some(q) => {
                            let mut qu = Uploader { f: q, bytes: 0 };
                            let w = QsaWeights {
                                w_q_idx: qu.bf16(&format!("{l}.w_q_idx"))?,
                                w_k_idx: qu.bf16(&format!("{l}.w_k_idx"))?,
                                w_head_w: qu.bf16(&format!("{l}.w_head_w"))?,
                                b_head_w: qu.f32(&format!("{l}.b_head_w"))?,
                                q_idx_norm: qu.bf16(&format!("{l}.q_idx_norm"))?,
                                k_idx_norm: qu.bf16(&format!("{l}.k_idx_norm"))?,
                                q_pool: qu.f32(&format!("{l}.q_pool"))?,
                                q_lora_a: qu.bf16(&format!("{l}.q_lora_A"))?,
                                q_lora_b: qu.bf16(&format!("{l}.q_lora_B"))?,
                                o_lora_a: qu.bf16(&format!("{l}.o_lora_A"))?,
                                o_lora_b: qu.bf16(&format!("{l}.o_lora_B"))?,
                            };
                            up.bytes += qu.bytes;
                            Some(w)
                        }
                        None => None,
                    };
                    Mixer::Full(FullAttnWeights {
                        qkv: up.w4(&format!("{p}.self_attn.qkv_proj.weight"))?,
                        o_proj: up.w4(&format!("{p}.self_attn.o_proj.weight"))?,
                        q_norm: up.f32(&format!("{p}.self_attn.q_norm.weight"))?,
                        k_norm: up.f32(&format!("{p}.self_attn.k_norm.weight"))?,
                        f_slot: cfg.full_attn_map[l].expect("full layer slot"),
                        qsa,
                    })
                }
            };
            let overrefusal_dir = match cfg.overrefusal_layers.iter().position(|&x| x == l) {
                Some(s_idx) if s_idx < mask.len() && mask[s_idx] => Some(DeviceBuffer::from_slice(&dirs[s_idx * d..(s_idx + 1) * d])?),
                _ => None,
            };
            layers.push(LayerWeights {
                in_norm: up.f32(&format!("{p}.input_layernorm.weight"))?,
                post_norm: up.f32(&format!("{p}.post_attention_layernorm.weight"))?,
                gate_up: up.w4(&format!("{p}.mlp.gate_up_proj.weight"))?,
                down: up.w4(&format!("{p}.mlp.down_proj.weight"))?,
                mixer,
                overrefusal_dir,
            });
        }

        let mut ncm = Vec::new();
        if let (true, Some(nf)) = (enable_ncm, bundle.ncm.as_ref()) {
            let mut s = 0;
            while nf.contains(&format!("pyramid.scales.{s}.codebook")) {
                let p = format!("pyramid.scales.{s}");
                let codebook = f32_tensor(nf, &format!("{p}.codebook"))?;
                if codebook.len() != NCM_NUM_CODES * NCM_CODE_DIM {
                    bail!("unexpected NCM codebook size");
                }
                let mut cb_norm = codebook.clone();
                for row in cb_norm.chunks_exact_mut(NCM_CODE_DIM) {
                    let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    row.iter_mut().for_each(|x| *x /= n);
                }
                let gate = f32_tensor(nf, &format!("{p}.gate"))?[0];
                ncm.push(NcmScaleWeights {
                    ln_w: DeviceBuffer::from_slice(&f32_tensor(nf, &format!("{p}.in_norm.weight"))?)?,
                    ln_b: DeviceBuffer::from_slice(&f32_tensor(nf, &format!("{p}.in_norm.bias"))?)?,
                    enc: DeviceBuffer::from_slice(&f32_tensor(nf, &format!("{p}.enc.weight"))?)?,
                    codebook: DeviceBuffer::from_slice(&codebook)?,
                    cb_norm: DeviceBuffer::from_slice(&cb_norm)?,
                    dec: DeviceBuffer::from_slice(&f32_tensor(nf, &format!("{p}.dec.weight"))?)?,
                    gate_tanh: gate.tanh(),
                });
                s += 1;
            }
        }

        // Computed with CUDA powf exactly like the reference's on-device `torch.arange(...)` expression.
        let inv_freq = DeviceBuffer::alloc(ROTARY_DIM / 2 * 4)?;
        unsafe {
            warpd_rope_inv_freq(inv_freq.as_ptr(), (ROTARY_DIM / 2) as i32, cfg.rope_theta as f32, ROTARY_DIM as i32, stream.raw());
        }
        stream.synchronize()?;
        let q4_signs = DeviceBuffer::from_slice(&rademacher_signs(HEAD_DIM, 202604))?;
        Ok(Self {
            embed,
            final_norm,
            loop_step_embed,
            shared_kv_gates,
            attn_res,
            wsp,
            layers,
            ncm,
            inv_freq,
            q4_signs,
            qsa_enabled: qsa_complete,
            qsa_block_size: qsa_bs,
            qsa_sink_tokens: qsa_sink,
            qsa_local_tokens: qsa_local,
            uploaded_bytes: up.bytes,
        })
    }
}
