//! Native GPU runtime for the looped Hua-4B: chunked paged prefill and CUDA-Graph batched decode
//! over the shared paged Q4 TurboQuant-KVarN KV pool — a line-by-line port of
//! `SwarmBatchRunner.prefill_chunk_into_slot` / `_run_decode_body_batched`
//! (`warp_engine/swarm_batcher.py`), using the exact `warp_kernels.cu` launchers.

use super::arch::*;
use super::bundle::Bundle;
use super::weights::*;
use crate::cuda::ffi::*;
use crate::cuda::runtime::*;
use crate::sampling::MAX_GPU_TOPK;
use crate::scheduler::pool::PoolBackend;
use crate::scheduler::radix::CkptBackend;
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub gpu: i32,
    /// Refuse to start unless the selected device has this PCI bus id (GPU isolation guard).
    pub require_pci: Option<String>,
    pub max_seqs: usize,
    pub pool_tokens: Option<usize>,
    pub max_ctx: usize,
    pub max_new_tokens: usize,
    pub max_loops: usize,
    pub prefill_chunk: usize,
    pub use_cuda_graph: bool,
    pub enable_ncm: bool,
    pub enable_overrefusal: bool,
    pub qsa_top_k_blocks: usize,
    pub qsa_min_ctx: usize,
    pub max_gpu_ckpts: Option<usize>,
    pub max_cpu_ckpts: Option<usize>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            gpu: 0,
            require_pci: None,
            max_seqs: 16,
            pool_tokens: None,
            max_ctx: 32768,
            max_new_tokens: 65536,
            max_loops: 3,
            prefill_chunk: 512,
            use_cuda_graph: true,
            enable_ncm: true,
            enable_overrefusal: true,
            qsa_top_k_blocks: std::env::var("WARP_QSA_TOP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(256),
            qsa_min_ctx: std::env::var("WARP_QSA_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(2048),
            max_gpu_ckpts: None,
            max_cpu_ckpts: None,
        }
    }
}

/// Device-resident paged KV pool + recurrent state pools shared by the engine and pool backend.
pub struct KvState {
    pub num_blocks: usize,
    pub max_seqs: usize,
    pub max_blocks: usize,
    pub num_full_slots: usize,
    pub num_dn_slots: usize,
    pub k_pool: DeviceBuffer,
    pub k_scale: DeviceBuffer,
    pub v_pool: DeviceBuffer,
    pub v_scale: DeviceBuffer,
    pub k_idx_pool: Option<DeviceBuffer>,
    pub k_idx_scale: Option<DeviceBuffer>,
    pub k_idx_cur: Option<DeviceBuffer>,
    pub dn_pool: DeviceBuffer,
    pub conv_pool: DeviceBuffer,
    pub block_tables: DeviceBuffer,
    pub dn_seq_bytes: usize,
    pub conv_seq_bytes: usize,
}

impl KvState {
    fn new(stream: &Stream, num_blocks: usize, max_seqs: usize, max_blocks: usize, nf: usize, nd: usize, qsa: bool) -> Result<Self> {
        let kv_elems = num_blocks * nf * KV_BLOCK * NUM_KV_HEADS * (HEAD_DIM / 2);
        let sc_elems = num_blocks * nf * KV_BLOCK * NUM_KV_HEADS;
        let ones = |n: usize| -> Result<DeviceBuffer> { DeviceBuffer::from_slice(&vec![1.0f32; n]) };
        let dn_seq_bytes = nd * DN_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * 2;
        let conv_seq_bytes = nd * DN_CONV_DIM * CONV_K * 2;
        let (k_idx_pool, k_idx_scale, k_idx_cur) = if qsa {
            (
                Some(DeviceBuffer::zeroed(num_blocks * nf * 4 * QSA_IDX_DIM, stream)?),
                Some(ones(num_blocks * nf * 4)?),
                Some(DeviceBuffer::zeroed(max_seqs * nf * 4 * QSA_IDX_DIM * 2, stream)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            num_blocks,
            max_seqs,
            max_blocks,
            num_full_slots: nf,
            num_dn_slots: nd,
            k_pool: DeviceBuffer::zeroed(kv_elems, stream)?,
            k_scale: ones(sc_elems)?,
            v_pool: DeviceBuffer::zeroed(kv_elems, stream)?,
            v_scale: ones(sc_elems)?,
            k_idx_pool,
            k_idx_scale,
            k_idx_cur,
            dn_pool: DeviceBuffer::zeroed(max_seqs * dn_seq_bytes, stream)?,
            conv_pool: DeviceBuffer::zeroed(max_seqs * conv_seq_bytes, stream)?,
            block_tables: DeviceBuffer::zeroed(max_seqs * max_blocks * 4, stream)?,
            dn_seq_bytes,
            conv_seq_bytes,
        })
    }

    pub fn bytes(&self) -> usize {
        let o = |b: &Option<DeviceBuffer>| b.as_ref().map(|x| x.bytes()).unwrap_or(0);
        self.k_pool.bytes() * 2
            + self.k_scale.bytes() * 2
            + o(&self.k_idx_pool)
            + o(&self.k_idx_scale)
            + o(&self.k_idx_cur)
            + self.dn_pool.bytes()
            + self.conv_pool.bytes()
            + self.block_tables.bytes()
    }
}

/// GPU implementation of the pool/radix side effects (block tables, recurrent zeroing,
/// two-tier checkpoint arenas). All copies are stream-ordered with the forward pass.
pub struct GpuPoolBackend {
    kv: Arc<KvState>,
    stream: Arc<Stream>,
    bt_mirror: PinnedBuffer<i32>,
    gpu_ckpt: DeviceBuffer,
    cpu_ckpt: PinnedBuffer<u8>,
    slot_bytes: usize,
}

impl GpuPoolBackend {
    fn new(kv: Arc<KvState>, stream: Arc<Stream>, max_gpu: usize, max_cpu: usize) -> Result<Self> {
        let slot_bytes = kv.dn_seq_bytes + kv.conv_seq_bytes;
        Ok(Self {
            bt_mirror: PinnedBuffer::new(kv.max_seqs * kv.max_blocks)?,
            gpu_ckpt: DeviceBuffer::alloc(max_gpu.max(1) * slot_bytes)?,
            cpu_ckpt: PinnedBuffer::new(max_cpu * slot_bytes)?,
            slot_bytes,
            kv,
            stream,
        })
    }

    fn seq_dn(&self, seq: usize) -> *mut c_void {
        self.kv.dn_pool.at::<u8>(seq * self.kv.dn_seq_bytes) as *mut c_void
    }
    fn seq_conv(&self, seq: usize) -> *mut c_void {
        self.kv.conv_pool.at::<u8>(seq * self.kv.conv_seq_bytes) as *mut c_void
    }
    fn gpu_slot(&self, s: usize) -> *mut u8 {
        self.gpu_ckpt.at::<u8>(s * self.slot_bytes)
    }
    fn cpu_slot(&self, s: usize) -> *mut u8 {
        unsafe { self.cpu_ckpt.as_ptr().add(s * self.slot_bytes) }
    }

    // SAFETY (all copies below): every pointer addresses buffers owned by `self.kv` / the checkpoint
    // arenas, sized for whole sequence slots, and all copies are ordered on the engine stream.
    fn copy_seq_to(&self, seq: usize, dst: *mut u8, kind_d2h: bool) -> Result<()> {
        let (dn, conv) = (self.kv.dn_seq_bytes, self.kv.conv_seq_bytes);
        let dst_conv = unsafe { dst.add(dn) } as *mut c_void;
        unsafe {
            if kind_d2h {
                self.stream.d2h(dst as *mut c_void, self.seq_dn(seq), dn)?;
                self.stream.d2h(dst_conv, self.seq_conv(seq), conv)
            } else {
                self.stream.d2d(dst as *mut c_void, self.seq_dn(seq), dn)?;
                self.stream.d2d(dst_conv, self.seq_conv(seq), conv)
            }
        }
    }

    fn copy_to_seq(&self, src: *const u8, seq: usize, kind_h2d: bool) -> Result<()> {
        let (dn, conv) = (self.kv.dn_seq_bytes, self.kv.conv_seq_bytes);
        let src_conv = unsafe { src.add(dn) } as *const c_void;
        unsafe {
            if kind_h2d {
                self.stream.h2d(self.seq_dn(seq), src as *const c_void, dn)?;
                self.stream.h2d(self.seq_conv(seq), src_conv, conv)
            } else {
                self.stream.d2d(self.seq_dn(seq), src as *const c_void, dn)?;
                self.stream.d2d(self.seq_conv(seq), src_conv, conv)
            }
        }
    }
}

impl CkptBackend for GpuPoolBackend {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.copy_seq_to(seq_slot, self.gpu_slot(gpu_slot), false)
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> {
        unsafe { self.stream.d2h(self.cpu_slot(cpu_slot) as *mut c_void, self.gpu_slot(gpu_slot) as *const c_void, self.slot_bytes)? };
        // Python demotes with non_blocking=False.
        self.stream.synchronize()
    }
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.copy_to_seq(self.gpu_slot(gpu_slot), seq_slot, false)
    }
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.copy_to_seq(self.cpu_slot(cpu_slot), seq_slot, true)
    }
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> {
        self.copy_seq_to(seq_slot, self.gpu_slot(gpu_slot), false)
    }
}

impl PoolBackend for GpuPoolBackend {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let base = slot * self.kv.max_blocks + start;
        let m = self.bt_mirror.as_mut_slice();
        for (i, &b) in blocks.iter().enumerate() {
            m[base + i] = b as i32;
        }
        unsafe {
            self.stream.h2d(
                self.kv.block_tables.at::<i32>(base) as *mut c_void,
                self.bt_mirror.as_ptr().add(base) as *const c_void,
                blocks.len() * 4,
            )
        }
    }
    fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
        unsafe {
            self.stream.memset(self.seq_dn(slot), 0, self.kv.dn_seq_bytes)?;
            self.stream.memset(self.seq_conv(slot), 0, self.kv.conv_seq_bytes)
        }
    }
}

/// Ring depth for async decode metadata H2D staging (`[tok_ids, slot_ids, pos_arr]`).
const DECODE_META_RING: usize = 32;

/// Static activation workspace shared by prefill (M <= m_max) and decode (M <= max_seqs).
struct Workspace {
    m_max: usize,
    h: DeviceBuffer,
    norm: DeviceBuffer,
    in_all: DeviceBuffer,
    qkv_silu: DeviceBuffer,
    core_out: DeviceBuffer,
    gn_out: DeviceBuffer,
    proj_out: DeviceBuffer,
    qkv_fa: DeviceBuffer,
    q_fa: DeviceBuffer,
    gate_fa: DeviceBuffer,
    melt_k: DeviceBuffer,
    melt_v: DeviceBuffer,
    fa_out: DeviceBuffer,
    o_rot: DeviceBuffer,
    gate_up: DeviceBuffer,
    swiglu: DeviceBuffer,
    hist: DeviceBuffer,
    ncm_ln: DeviceBuffer,
    ncm_z: DeviceBuffer,
    ncm_res: DeviceBuffer,
    ncm_q: DeviceBuffer,
    ncm_delta: DeviceBuffer,
    wsp_t: DeviceBuffer,
    dequant: DeviceBuffer,
    mlp_bar: DeviceBuffer,
    po: DeviceBuffer,
    pm: DeviceBuffer,
    pl: DeviceBuffer,
    po_sp: DeviceBuffer,
    pm_sp: DeviceBuffer,
    pl_sp: DeviceBuffer,
    logits: DeviceBuffer,
    tok_ids: DeviceBuffer,
    /// Contiguous `[tok_ids[max_seqs], slot_ids[max_seqs], pos_arr[max_seqs]]` for 1-DMA decode H2D.
    decode_meta: DeviceBuffer,
    pf_scalars: DeviceBuffer,
    qsa_q_raw: DeviceBuffer,
    qsa_k_raw: DeviceBuffer,
    qsa_hw_raw: DeviceBuffer,
    qsa_q_out: DeviceBuffer,
    qsa_hw_out: DeviceBuffer,
    qsa_scores: DeviceBuffer,
    qsa_sel: DeviceBuffer,
    lora_tmp: DeviceBuffer,
    k_all: DeviceBuffer,
    v_all: DeviceBuffer,
    max_kv: usize,
    // pinned staging
    h_tok: PinnedBuffer<i32>,
    /// Ring of `DECODE_META_RING` contiguous `[tok_ids, slot_ids, pos_arr]` staging frames.
    h_decode_meta: PinnedBuffer<i32>,
    h_scalars: PinnedBuffer<i32>,
    h_logits: PinnedBuffer<u16>,
    // GPU sampling / grammar bitmask staging
    d_argmax_ids: DeviceBuffer,
    h_argmax_ids: PinnedBuffer<i32>,
    d_topk_vals: DeviceBuffer,
    d_topk_ids: DeviceBuffer,
    h_topk_vals: PinnedBuffer<f32>,
    h_topk_ids: PinnedBuffer<i32>,
    bitmask_stride: usize,
    d_bitmask: DeviceBuffer,
    h_bitmask: PinnedBuffer<u32>,
}

#[derive(Clone, Copy)]
enum Mode {
    Decode,
    Prefill { slot: usize, pos0: usize },
}

pub struct Engine {
    pub cfg: ArchConfig,
    pub w: ModelWeights,
    pub kv: Arc<KvState>,
    pub stream: Arc<Stream>,
    blas: Cublas,
    ws: Workspace,
    pub device: DeviceInfo,
    pub opts: EngineOptions,
    pub num_splits: usize,
    pub num_splits_sparse: usize,
    pub qsa_sink_mb: usize,
    pub qsa_local_mb: usize,
    pub qsa_k_sel: usize,
    pub qsa_cap_max: usize,
    w4_gemv_max_m: usize,
    use_w4_tc: bool,
    use_w4_tc_m1: bool,
    w4_tc_max_m: usize,
    use_dn_chunk: bool,
    use_mlp_megakernel: bool,
    decode_meta_ring: usize,
    decode_meta_unsynced: usize,
    graphs: HashMap<(usize, usize, usize), Option<CudaGraph>>,
    pub load_time_s: f64,
}

fn bf(n: usize) -> usize {
    n * 2
}
fn f4(n: usize) -> usize {
    n * 4
}

/// CUDA-Graph-friendly QSA score capacity (0 = dense fast path); `_qsa_cap_for_pos`.
pub fn qsa_cap_for_pos(enabled: bool, min_ctx: usize, k_sel: usize, max_pos: usize) -> usize {
    if !enabled || max_pos < min_ctx {
        return 0;
    }
    let need_mb = ((max_pos + 4) >> 2).max(k_sel);
    for cap in [1024usize, 4096, 16384, 65536] {
        if need_mb <= cap {
            return cap;
        }
    }
    need_mb.div_ceil(4096) * 4096
}

impl Engine {
    /// Returns the engine, its pool backend and the `(max_gpu_ckpts, max_cpu_ckpts)` radix tier sizes.
    pub fn load(bundle: &Bundle, opts: EngineOptions) -> Result<(Engine, GpuPoolBackend, (usize, usize))> {
        let t0 = std::time::Instant::now();
        let device = select_device(opts.gpu, opts.require_pci.as_deref())?;
        let cfg = ArchConfig::from_bundle(bundle, opts.max_loops)?;
        let stream = Arc::new(Stream::new()?);
        let blas = Cublas::new(&stream)?;
        let w = ModelWeights::upload(bundle, &cfg, opts.enable_ncm, &stream)?;

        let total_gb = device.total_mem as f64 / (1u64 << 30) as f64;
        let pool_tokens = opts.pool_tokens.unwrap_or(if total_gb >= 24.0 { 524288 } else { 262144 });
        let num_blocks = (pool_tokens / KV_BLOCK).max(64);
        let max_seq_len = opts.max_ctx + opts.max_new_tokens;
        let max_blocks = max_seq_len.div_ceil(KV_BLOCK);
        let kv =
            Arc::new(KvState::new(&stream, num_blocks, opts.max_seqs, max_blocks, cfg.num_full_slots, cfg.num_dn_slots, w.qsa_enabled)?);
        let max_gpu = opts.max_gpu_ckpts.unwrap_or(if total_gb >= 24.0 { 16 } else { 8 });
        let max_cpu = opts.max_cpu_ckpts.unwrap_or(if total_gb >= 24.0 { 64 } else { 48 });
        let backend = GpuPoolBackend::new(kv.clone(), stream.clone(), max_gpu, max_cpu)?;

        let num_splits = if device.sm_count <= 96 { 64 } else { 128 };
        let num_splits_sparse = num_splits.min(16);
        let qsa_sink_mb = w.qsa_sink_tokens / w.qsa_block_size;
        let qsa_local_mb = w.qsa_local_tokens / w.qsa_block_size + 1;
        let qsa_k_sel = qsa_sink_mb + qsa_local_mb + opts.qsa_top_k_blocks;
        let qsa_cap_max = qsa_cap_for_pos(w.qsa_enabled, 0, qsa_k_sel, max_seq_len).max(1024);

        let idle_chunk_default = if total_gb >= 24.0 { 2048 } else { 1024 };
        let idle_prefill_chunk = std::env::var("WARP_IDLE_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(idle_chunk_default);
        let idle_prefill_chunk = (idle_prefill_chunk / KV_BLOCK).max(1) * KV_BLOCK;
        let env_bool = |name: &str, default: bool| -> bool {
            match std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
                Some("1" | "true" | "yes") => true,
                Some("0" | "false" | "no") => false,
                _ => default,
            }
        };
        let w4_gemv_max_m = std::env::var("WARP_W4_GEMV_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, 16);
        let use_w4_tc = env_bool("WARP_W4_TC", true);
        // A/B verified on RTX 5090: `launch_w4a16_gemv` wins at M=1 (296 vs 289 tok/s T=1),
        // `warpd_w4_tc` wins at M=2..64 (906 vs 769 tok/s C=16), and vectorized dequant + cuBLAS
        // wins at M>64 compute-bound prefill (8,059+ vs 6,794 tok/s).
        let use_w4_tc_m1 = env_bool("WARP_W4_TC_M1", false);
        let w4_tc_max_m = std::env::var("WARP_W4_TC_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64);
        let use_dn_chunk = env_bool("WARP_DN_CHUNK", true);
        let use_mlp_megakernel = env_bool("WARP_MLP_MEGAKERNEL", false);

        let ws = Self::alloc_workspace(
            &stream,
            &cfg,
            &opts,
            &w,
            idle_prefill_chunk,
            num_splits,
            num_splits_sparse,
            qsa_k_sel,
            qsa_cap_max,
        )?;
        stream.synchronize()?;
        let eng = Engine {
            cfg,
            w,
            kv,
            stream,
            blas,
            ws,
            device,
            num_splits,
            num_splits_sparse,
            qsa_sink_mb,
            qsa_local_mb,
            qsa_k_sel,
            qsa_cap_max,
            w4_gemv_max_m,
            use_w4_tc,
            use_w4_tc_m1,
            w4_tc_max_m,
            use_dn_chunk,
            use_mlp_megakernel,
            decode_meta_ring: 0,
            decode_meta_unsynced: 0,
            graphs: HashMap::new(),
            load_time_s: t0.elapsed().as_secs_f64(),
            opts,
        };
        Ok((eng, backend, (max_gpu, max_cpu)))
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_workspace(
        stream: &Stream,
        cfg: &ArchConfig,
        opts: &EngineOptions,
        w: &ModelWeights,
        idle_prefill_chunk: usize,
        num_splits: usize,
        splits_sp: usize,
        k_sel: usize,
        cap_max: usize,
    ) -> Result<Workspace> {
        let m = opts.prefill_chunk.max(idle_prefill_chunk).max(opts.max_seqs);
        let b = opts.max_seqs;
        let d = cfg.hidden;
        let i = cfg.inter;
        let pad = 16;
        let a = |bytes: usize| DeviceBuffer::alloc(bytes);
        let z = |bytes: usize| DeviceBuffer::zeroed(bytes, stream);
        let max_dq = w.layers.iter().flat_map(|l| {
            let mut v = vec![l.gate_up.n * l.gate_up.k, l.down.n * l.down.k];
            match &l.mixer {
                Mixer::Linear(x) => v.extend([x.in_proj.n * x.in_proj.k, x.out_proj.n * x.out_proj.k]),
                Mixer::Full(x) => v.extend([x.qkv.n * x.qkv.k, x.o_proj.n * x.o_proj.k]),
            }
            v
        });
        let max_dq = max_dq.max().unwrap_or(0);
        let max_kv = opts.max_ctx + m;
        let bitmask_stride = cfg.vocab.div_ceil(32);
        Ok(Workspace {
            m_max: m,
            h: z(bf((m + pad) * d))?,
            norm: z(bf((m + pad) * d))?,
            in_all: a(bf(m * DN_IN_PROJ_DIM))?,
            qkv_silu: a(bf(m * DN_CONV_DIM))?,
            core_out: a(bf(m * DN_GN_DIM))?,
            gn_out: a(bf(m * DN_GN_DIM))?,
            proj_out: a(bf(m * d))?,
            qkv_fa: a(bf(m * QKV_FA_DIM))?,
            q_fa: z(bf((m + pad) * ATTN_OUT_DIM))?,
            gate_fa: a(bf(m * ATTN_OUT_DIM))?,
            melt_k: a(bf(m * NUM_KV_HEADS * HEAD_DIM))?,
            melt_v: a(bf(m * NUM_KV_HEADS * HEAD_DIM))?,
            fa_out: a(bf(m * ATTN_OUT_DIM))?,
            o_rot: a(bf(m * ATTN_OUT_DIM))?,
            gate_up: a(bf(m * 2 * i))?,
            swiglu: a(bf(m * i))?,
            hist: a(bf(LOOP_TABLE * m * d))?,
            ncm_ln: a(f4(m * d))?,
            ncm_z: a(f4(m * NCM_CODE_DIM))?,
            ncm_res: a(f4(m * NCM_CODE_DIM))?,
            ncm_q: a(f4(m * NCM_CODE_DIM))?,
            ncm_delta: a(f4(m * d))?,
            wsp_t: a(bf(m * 4))?,
            dequant: a(bf(max_dq))?,
            mlp_bar: z(4 * 4)?,
            po: a(f4(b * NUM_Q_HEADS * num_splits * HEAD_DIM))?,
            pm: a(f4(b * NUM_Q_HEADS * num_splits))?,
            pl: a(f4(b * NUM_Q_HEADS * num_splits))?,
            po_sp: a(f4(b * NUM_Q_HEADS * splits_sp * HEAD_DIM))?,
            pm_sp: a(f4(b * NUM_Q_HEADS * splits_sp))?,
            pl_sp: a(f4(b * NUM_Q_HEADS * splits_sp))?,
            logits: a(bf(b * cfg.vocab))?,
            tok_ids: z(4 * m)?,
            decode_meta: z(4 * 3 * b)?,
            pf_scalars: z(4 * 2)?,
            // Zero-init once so skipping w_q_idx / w_head_w GEMMs below qsa_min_ctx never reads garbage.
            qsa_q_raw: z(bf(b * QSA_IDX_HEADS * QSA_IDX_DIM))?,
            qsa_k_raw: a(bf(m * QSA_IDX_DIM))?,
            qsa_hw_raw: z(bf(b * QSA_IDX_HEADS))?,
            qsa_q_out: a(bf(b * QSA_IDX_HEADS * QSA_IDX_DIM))?,
            qsa_hw_out: a(f4(b * QSA_IDX_HEADS))?,
            qsa_scores: a(f4(b * cap_max))?,
            qsa_sel: z(4 * cfg.num_full_slots * b * k_sel)?,
            lora_tmp: a(bf(m * QSA_LORA_RANK))?,
            k_all: a(bf(max_kv * NUM_KV_HEADS * HEAD_DIM))?,
            v_all: a(bf(max_kv * NUM_KV_HEADS * HEAD_DIM))?,
            max_kv,
            h_tok: PinnedBuffer::new(m)?,
            h_decode_meta: PinnedBuffer::new(DECODE_META_RING * 3 * b)?,
            h_scalars: PinnedBuffer::new(2)?,
            h_logits: PinnedBuffer::new(b * cfg.vocab)?,
            d_argmax_ids: a(f4(b))?,
            h_argmax_ids: PinnedBuffer::new(b)?,
            d_topk_vals: a(f4(b * MAX_GPU_TOPK))?,
            d_topk_ids: a(f4(b * MAX_GPU_TOPK))?,
            h_topk_vals: PinnedBuffer::new(b * MAX_GPU_TOPK)?,
            h_topk_ids: PinnedBuffer::new(b * MAX_GPU_TOPK)?,
            bitmask_stride,
            d_bitmask: a(f4(b * bitmask_stride))?,
            h_bitmask: PinnedBuffer::new(b * bitmask_stride)?,
        })
    }

    #[inline]
    fn s(&self) -> cudaStream_t {
        self.stream.raw()
    }

    #[inline]
    fn decode_tok_ids_ptr(&self) -> *const i32 {
        self.ws.decode_meta.as_ptr::<i32>() as *const i32
    }

    #[inline]
    fn slot_ids_ptr(&self) -> *const i32 {
        self.ws.decode_meta.at::<i32>(self.opts.max_seqs) as *const i32
    }

    #[inline]
    fn pos_arr_ptr(&self) -> *const i32 {
        self.ws.decode_meta.at::<i32>(2 * self.opts.max_seqs) as *const i32
    }

    /// Batch-scaled split-KV count (depends only on `b`, so zero extra CUDA Graph keys).
    #[inline]
    fn dense_splits(&self, b: usize) -> usize {
        let b = b.max(1);
        if self.w.qsa_enabled {
            // Dense decode only runs below `qsa_min_ctx` (default 2048): avoid 512 MB partial_o zeroing at B=16.
            (self.num_splits / b).clamp(8, 32.min(self.num_splits))
        } else {
            (self.num_splits / b).clamp(16, self.num_splits)
        }
    }

    #[inline]
    fn sparse_splits(&self, b: usize) -> usize {
        (self.num_splits_sparse / b.max(1)).clamp(4, self.num_splits_sparse)
    }

    /// Maximum prefill chunk length supported by the static workspace (used for idle cold prefill).
    #[inline]
    pub fn max_prefill_chunk(&self) -> usize {
        self.ws.m_max
    }

    /// Device pointer to `[B, vocab]` BF16 logits (for direct GPU argmax / top-k sampling hooks).
    #[inline]
    pub fn logits_device_ptr(&self) -> *const c_void {
        self.ws.logits.ptr() as *const c_void
    }

    /// W4A16 linear: fused Tensor-Core GEMM / fast GEMV (`warpd_w4_tc`) with zero HBM dequant traffic,
    /// or fallback to `launch_w4a16_gemv` / dequant + cuBLAS when toggled off for A/B benchmarking.
    fn linear(&self, lin: &W4Linear, x: *const c_void, m: usize, out: *mut c_void) -> Result<()> {
        if self.use_w4_tc && ((m == 1 && self.use_w4_tc_m1) || (m >= 2 && m <= self.w4_tc_max_m)) {
            unsafe {
                warpd_w4_tc(x, lin.w.as_ptr(), lin.s.ptr(), out, m as i32, lin.n as i32, lin.k as i32, self.s());
            }
            return Ok(());
        }
        if m <= self.w4_gemv_max_m {
            unsafe {
                launch_w4a16_gemv(x, lin.w.as_ptr(), lin.s.ptr(), out, m as i32, lin.n as i32, lin.k as i32, self.s());
            }
            Ok(())
        } else {
            unsafe {
                warpd_w4a16_dequant_bf16_vec(lin.w.as_ptr(), lin.s.ptr(), self.ws.dequant.ptr(), lin.n as i32, lin.k as i32, self.s());
            }
            self.blas.gemm_bf16_nt(m, lin.n, lin.k, x, lin.k, self.ws.dequant.ptr(), lin.k, out, lin.n, 0.0)
        }
    }
    fn run_layer(&self, l: usize, lp: usize, m: usize, mode: Mode, qsa_cap: usize) -> Result<()> {
        let ws = &self.ws;
        let kv = &*self.kv;
        let layer = &self.w.layers[l];
        let d = self.cfg.hidden;
        let eps = self.cfg.eps;
        let s = self.s();
        let mi = m as i32;
        unsafe {
            launch_rmsnorm_zero(ws.h.ptr(), layer.in_norm.as_ptr(), ws.norm.ptr(), mi, d as i32, eps, s);
        }
        match &layer.mixer {
            Mixer::Linear(la) => {
                let dn_s = self.cfg.dn_slot(l, lp);
                self.linear(&la.in_proj, ws.norm.ptr(), m, ws.in_all.ptr())?;
                unsafe {
                    match mode {
                        Mode::Decode => {
                            launch_causal_conv1d_silu_batch(
                                ws.in_all.ptr(),
                                DN_IN_PROJ_DIM as i32,
                                kv.conv_pool.ptr(),
                                self.slot_ids_ptr(),
                                kv.num_dn_slots as i32,
                                dn_s as i32,
                                la.conv_w.ptr(),
                                ws.qkv_silu.ptr(),
                                mi,
                                DN_CONV_DIM as i32,
                                1,
                                s,
                            );
                            launch_deltanet_recurrent_batch_bf16(
                                ws.qkv_silu.ptr(),
                                ws.in_all.ptr(),
                                DN_IN_PROJ_DIM as i32,
                                la.beta_bias.as_ptr(),
                                la.a_log.as_ptr(),
                                la.dt_bias.as_ptr(),
                                kv.dn_pool.ptr(),
                                self.slot_ids_ptr(),
                                kv.num_dn_slots as i32,
                                dn_s as i32,
                                ws.core_out.ptr(),
                                mi,
                                1,
                                s,
                            );
                        }
                        Mode::Prefill { slot, .. } => {
                            let idx = slot * kv.num_dn_slots + dn_s;
                            let conv_state = kv.conv_pool.at::<u16>(idx * DN_CONV_DIM * CONV_K) as *mut c_void;
                            let dn_state = kv.dn_pool.at::<u16>(idx * DN_HEADS * DN_HEAD_DIM * DN_HEAD_DIM) as *mut c_void;
                            launch_causal_conv1d_silu_step(
                                ws.in_all.ptr(),
                                DN_IN_PROJ_DIM as i32,
                                conv_state,
                                la.conv_w.ptr(),
                                ws.qkv_silu.ptr(),
                                mi,
                                DN_CONV_DIM as i32,
                                1,
                                s,
                            );
                            if self.use_dn_chunk && m >= 16 {
                                warpd_deltanet_chunk_prefill_bf16(
                                    ws.qkv_silu.ptr(),
                                    ws.in_all.ptr(),
                                    DN_IN_PROJ_DIM as i32,
                                    la.beta_bias.as_ptr(),
                                    la.a_log.as_ptr(),
                                    la.dt_bias.as_ptr(),
                                    dn_state,
                                    ws.core_out.ptr(),
                                    mi,
                                    1,
                                    s,
                                );
                            } else {
                                launch_deltanet_recurrent_step_bf16(
                                    ws.qkv_silu.ptr(),
                                    ws.in_all.ptr(),
                                    DN_IN_PROJ_DIM as i32,
                                    la.beta_bias.as_ptr(),
                                    la.a_log.as_ptr(),
                                    la.dt_bias.as_ptr(),
                                    dn_state,
                                    ws.core_out.ptr(),
                                    mi,
                                    1,
                                    s,
                                );
                            }
                        }
                    }
                    launch_rmsnorm_gated(
                        ws.core_out.ptr(),
                        ws.in_all.ptr(),
                        DN_IN_PROJ_DIM as i32,
                        la.gn_w.as_ptr(),
                        ws.gn_out.ptr(),
                        mi,
                        eps,
                        s,
                    );
                }
                self.linear(&la.out_proj, ws.gn_out.ptr(), m, ws.proj_out.ptr())?;
            }
            Mixer::Full(fa) => {
                let f_slot = fa.f_slot as i32;
                let write_kv = lp == 0 || !self.cfg.is_core(l);
                let gates = &self.w.shared_kv_gates;
                let melt_g = gates[lp.min(gates.len() - 1)];
                self.linear(&fa.qkv, ws.norm.ptr(), m, ws.qkv_fa.ptr())?;
                let bt = kv.block_tables.as_ptr::<i32>();
                let mb = kv.max_blocks as i32;
                match mode {
                    Mode::Decode => self.full_attn_decode(fa, m, write_kv, melt_g, qsa_cap)?,
                    Mode::Prefill { slot, pos0 } => {
                        let l_tok = m;
                        unsafe {
                            launch_qkv_rope_kvwrite_paged_q4(
                                ws.qkv_fa.ptr(),
                                fa.q_norm.as_ptr(),
                                fa.k_norm.as_ptr(),
                                self.w.inv_freq.as_ptr(),
                                self.w.q4_signs.as_ptr(),
                                ws.pf_scalars.at::<i32>(1),
                                ws.pf_scalars.at::<i32>(0),
                                bt,
                                mb,
                                f_slot,
                                ws.q_fa.ptr(),
                                ws.gate_fa.ptr(),
                                kv.k_pool.as_ptr(),
                                kv.k_scale.as_ptr(),
                                kv.v_pool.as_ptr(),
                                kv.v_scale.as_ptr(),
                                ws.melt_k.ptr(),
                                ws.melt_v.ptr(),
                                melt_g,
                                mi,
                                write_kv as i32,
                                1,
                                eps,
                                s,
                            );
                        }
                        if let (true, Some(q)) = (write_kv, fa.qsa.as_ref()) {
                            self.blas.gemm_bf16_nt(
                                l_tok,
                                QSA_IDX_DIM,
                                d,
                                ws.norm.ptr(),
                                d,
                                q.w_k_idx.ptr(),
                                d,
                                ws.qsa_k_raw.ptr(),
                                QSA_IDX_DIM,
                                0.0,
                            )?;
                            let cur = kv.k_idx_cur.as_ref().unwrap().at::<u16>((slot * kv.num_full_slots + fa.f_slot) * 4 * QSA_IDX_DIM);
                            unsafe {
                                warpd_qsa_kidx_prefill(
                                    ws.qsa_k_raw.ptr(),
                                    q.k_idx_norm.ptr(),
                                    q.q_pool.as_ptr(),
                                    self.w.inv_freq.as_ptr(),
                                    cur as *mut c_void,
                                    kv.block_tables.at::<i32>(slot * kv.max_blocks),
                                    f_slot,
                                    kv.k_idx_pool.as_ref().unwrap().as_ptr(),
                                    kv.k_idx_scale.as_ref().unwrap().as_ptr(),
                                    pos0 as i32,
                                    mi,
                                    eps,
                                    s,
                                );
                            }
                        }
                        let kv_len = pos0 + l_tok;
                        if kv_len > ws.max_kv {
                            bail!("prefill kv_len {kv_len} exceeds workspace capacity {}", ws.max_kv);
                        }
                        // On looped MELT passes (`!write_kv`), rows `[pos0, kv_len)` are overwritten by melt_k/v below.
                        let dequant_len = if write_kv { kv_len } else { pos0 };
                        if dequant_len > 0 {
                            unsafe {
                                launch_dequant_paged_q4_prefix(
                                    kv.k_pool.as_ptr(),
                                    kv.k_scale.as_ptr(),
                                    kv.v_pool.as_ptr(),
                                    kv.v_scale.as_ptr(),
                                    bt,
                                    slot as i32,
                                    mb,
                                    f_slot,
                                    ws.k_all.ptr(),
                                    ws.v_all.ptr(),
                                    dequant_len as i32,
                                    s,
                                );
                            }
                        }
                        if !write_kv {
                            let row = NUM_KV_HEADS * HEAD_DIM;
                            // SAFETY: melt tail rows [pos0, pos0+L) lie inside k_all/v_all (kv_len checked above).
                            unsafe {
                                self.stream.d2d(ws.k_all.at::<u16>(pos0 * row) as *mut c_void, ws.melt_k.ptr(), bf(l_tok * row))?;
                                self.stream.d2d(ws.v_all.at::<u16>(pos0 * row) as *mut c_void, ws.melt_v.ptr(), bf(l_tok * row))?;
                            }
                        }
                        unsafe {
                            warpd_prefill_attn(ws.q_fa.ptr(), ws.k_all.ptr(), ws.v_all.ptr(), ws.o_rot.ptr(), mi, pos0 as i32, s);
                            warpd_unrotate_gate(
                                ws.o_rot.ptr(),
                                ws.gate_fa.ptr(),
                                self.w.q4_signs.as_ptr(),
                                ws.fa_out.ptr(),
                                mi * NUM_Q_HEADS as i32,
                                s,
                            );
                        }
                        self.linear(&fa.o_proj, ws.fa_out.ptr(), m, ws.proj_out.ptr())?;
                    }
                }
            }
        }
        // MLP: fused m1 kernel (or opt-in persistent megakernel) at B=1 decode; GEMV/dequant + SwiGLU otherwise.
        if matches!(mode, Mode::Decode) && m == 1 {
            unsafe {
                if self.use_mlp_megakernel {
                    launch_w4a16_mlp_megakernel_m1(
                        ws.proj_out.ptr(),
                        ws.h.ptr(),
                        layer.post_norm.as_ptr(),
                        layer.gate_up.w.as_ptr(),
                        layer.gate_up.s.ptr(),
                        layer.down.w.as_ptr(),
                        layer.down.s.ptr(),
                        ws.norm.ptr(),
                        ws.swiglu.ptr(),
                        ws.mlp_bar.as_ptr(),
                        d as i32,
                        self.cfg.inter as i32,
                        eps,
                        s,
                    );
                } else {
                    launch_w4a16_mlp_fused_m1(
                        ws.proj_out.ptr(),
                        ws.h.ptr(),
                        layer.post_norm.as_ptr(),
                        layer.gate_up.w.as_ptr(),
                        layer.gate_up.s.ptr(),
                        layer.down.w.as_ptr(),
                        layer.down.s.ptr(),
                        ws.norm.ptr(),
                        ws.swiglu.ptr(),
                        d as i32,
                        self.cfg.inter as i32,
                        eps,
                        s,
                    );
                }
            }
        } else {
            unsafe {
                launch_add_rmsnorm_zero(ws.proj_out.ptr(), ws.h.ptr(), layer.post_norm.as_ptr(), ws.norm.ptr(), mi, d as i32, eps, s);
            }
            self.linear(&layer.gate_up, ws.norm.ptr(), m, ws.gate_up.ptr())?;
            unsafe {
                launch_swiglu(ws.gate_up.ptr(), ws.swiglu.ptr(), mi, self.cfg.inter as i32, s);
            }
            self.linear(&layer.down, ws.swiglu.ptr(), m, ws.proj_out.ptr())?;
            unsafe {
                warpd_add_inplace_bf16(ws.h.ptr(), ws.proj_out.ptr(), (m * d) as i64, s);
            }
        }
        if self.opts.enable_overrefusal
            && let Some(dir) = &layer.overrefusal_dir
        {
            unsafe {
                launch_overrefusal_project(ws.h.ptr(), dir.as_ptr(), self.cfg.overrefusal_strength, mi, d as i32, s);
            }
        }
        Ok(())
    }

    fn full_attn_decode(&self, fa: &FullAttnWeights, b: usize, write_kv: bool, melt_g: f32, qsa_cap: usize) -> Result<()> {
        let ws = &self.ws;
        let kv = &*self.kv;
        let d = self.cfg.hidden;
        let s = self.s();
        let bi = b as i32;
        let bt = kv.block_tables.as_ptr::<i32>();
        let mb = kv.max_blocks as i32;
        let f_slot = fa.f_slot as i32;
        let eps = self.cfg.eps;
        let qsa = fa.qsa.as_ref().filter(|_| self.w.qsa_enabled);
        let use_sparse = qsa.is_some() && qsa_cap > 0;
        let k_sel = self.qsa_k_sel;
        let sel = ws.qsa_sel.at::<i32>(fa.f_slot * self.opts.max_seqs * k_sel);
        if let (true, Some(q)) = (use_sparse, qsa) {
            self.blas.gemm_bf16_nt(b, QSA_LORA_RANK, d, ws.norm.ptr(), d, q.q_lora_a.ptr(), d, ws.lora_tmp.ptr(), QSA_LORA_RANK, 0.0)?;
            self.blas.gemm_bf16_nt(
                b,
                8192,
                QSA_LORA_RANK,
                ws.lora_tmp.ptr(),
                QSA_LORA_RANK,
                q.q_lora_b.ptr(),
                QSA_LORA_RANK,
                ws.qkv_fa.ptr(),
                QKV_FA_DIM,
                1.0,
            )?;
        }
        unsafe {
            launch_qkv_rope_kvwrite_paged_q4(
                ws.qkv_fa.ptr(),
                fa.q_norm.as_ptr(),
                fa.k_norm.as_ptr(),
                self.w.inv_freq.as_ptr(),
                self.w.q4_signs.as_ptr(),
                self.pos_arr_ptr(),
                self.slot_ids_ptr(),
                bt,
                mb,
                f_slot,
                ws.q_fa.ptr(),
                ws.gate_fa.ptr(),
                kv.k_pool.as_ptr(),
                kv.k_scale.as_ptr(),
                kv.v_pool.as_ptr(),
                kv.v_scale.as_ptr(),
                ws.melt_k.ptr(),
                ws.melt_v.ptr(),
                melt_g,
                bi,
                write_kv as i32,
                0,
                eps,
                s,
            );
        }
        if let (true, Some(q)) = (write_kv, qsa) {
            // Only k_idx feeds k_idx_pool maintenance; q_idx and head_w are read solely by sparse scoring.
            self.blas.gemm_bf16_nt(b, QSA_IDX_DIM, d, ws.norm.ptr(), d, q.w_k_idx.ptr(), d, ws.qsa_k_raw.ptr(), QSA_IDX_DIM, 0.0)?;
            if use_sparse {
                let qd = QSA_IDX_HEADS * QSA_IDX_DIM;
                self.blas.gemm_bf16_nt(b, qd, d, ws.norm.ptr(), d, q.w_q_idx.ptr(), d, ws.qsa_q_raw.ptr(), qd, 0.0)?;
                self.blas.gemm_bf16_nt(b, QSA_IDX_HEADS, d, ws.norm.ptr(), d, q.w_head_w.ptr(), d, ws.qsa_hw_raw.ptr(), QSA_IDX_HEADS, 0.0)?;
            }
            unsafe {
                launch_qsa_prep_and_kvwrite_paged_q8(
                    ws.qsa_q_raw.ptr(),
                    ws.qsa_k_raw.ptr(),
                    ws.qsa_hw_raw.ptr(),
                    q.b_head_w.as_ptr(),
                    q.q_idx_norm.ptr(),
                    q.k_idx_norm.ptr(),
                    q.q_pool.as_ptr(),
                    self.w.inv_freq.as_ptr(),
                    self.pos_arr_ptr(),
                    self.slot_ids_ptr(),
                    bt,
                    mb,
                    f_slot,
                    ws.qsa_q_out.ptr(),
                    ws.qsa_hw_out.as_ptr(),
                    kv.k_idx_cur.as_ref().unwrap().ptr(),
                    kv.k_idx_pool.as_ref().unwrap().as_ptr(),
                    kv.k_idx_scale.as_ref().unwrap().as_ptr(),
                    bi,
                    1,
                    eps,
                    s,
                );
                if use_sparse {
                    launch_qsa_indexer_score_paged_q8(
                        ws.qsa_q_out.ptr(),
                        ws.qsa_hw_out.as_ptr(),
                        kv.k_idx_pool.as_ref().unwrap().as_ptr(),
                        kv.k_idx_scale.as_ref().unwrap().as_ptr(),
                        self.pos_arr_ptr(),
                        self.slot_ids_ptr(),
                        bt,
                        mb,
                        f_slot,
                        ws.qsa_scores.as_ptr(),
                        bi,
                        qsa_cap as i32,
                        self.qsa_sink_mb as i32,
                        self.qsa_local_mb as i32,
                        s,
                    );
                    warpd_topk_rows(ws.qsa_scores.as_ptr(), bi, qsa_cap as i32, k_sel as i32, sel, s);
                }
            }
        }
        unsafe {
            if use_sparse {
                launch_flash_decode_paged_q4_sparse(
                    ws.q_fa.ptr(),
                    kv.k_pool.as_ptr(),
                    kv.k_scale.as_ptr(),
                    kv.v_pool.as_ptr(),
                    kv.v_scale.as_ptr(),
                    ws.melt_k.ptr(),
                    ws.melt_v.ptr(),
                    ws.gate_fa.ptr(),
                    self.w.q4_signs.as_ptr(),
                    self.pos_arr_ptr(),
                    self.slot_ids_ptr(),
                    bt,
                    mb,
                    f_slot,
                    sel,
                    k_sel as i32,
                    ws.po_sp.as_ptr(),
                    ws.pm_sp.as_ptr(),
                    ws.pl_sp.as_ptr(),
                    ws.fa_out.ptr(),
                    bi,
                    self.sparse_splits(b) as i32,
                    (!write_kv) as i32,
                    s,
                );
            } else {
                launch_flash_decode_paged_q4(
                    ws.q_fa.ptr(),
                    kv.k_pool.as_ptr(),
                    kv.k_scale.as_ptr(),
                    kv.v_pool.as_ptr(),
                    kv.v_scale.as_ptr(),
                    ws.melt_k.ptr(),
                    ws.melt_v.ptr(),
                    ws.gate_fa.ptr(),
                    self.w.q4_signs.as_ptr(),
                    self.pos_arr_ptr(),
                    self.slot_ids_ptr(),
                    bt,
                    mb,
                    f_slot,
                    ws.po.as_ptr(),
                    ws.pm.as_ptr(),
                    ws.pl.as_ptr(),
                    ws.fa_out.ptr(),
                    bi,
                    self.dense_splits(b) as i32,
                    (!write_kv) as i32,
                    s,
                );
            }
        }
        self.linear(&fa.o_proj, ws.fa_out.ptr(), b, ws.proj_out.ptr())?;
        if let (true, Some(q)) = (use_sparse, qsa) {
            self.blas.gemm_bf16_nt(
                b,
                QSA_LORA_RANK,
                ATTN_OUT_DIM,
                ws.fa_out.ptr(),
                ATTN_OUT_DIM,
                q.o_lora_a.ptr(),
                ATTN_OUT_DIM,
                ws.lora_tmp.ptr(),
                QSA_LORA_RANK,
                0.0,
            )?;
            self.blas.gemm_bf16_nt(
                b,
                d,
                QSA_LORA_RANK,
                ws.lora_tmp.ptr(),
                QSA_LORA_RANK,
                q.o_lora_b.ptr(),
                QSA_LORA_RANK,
                ws.proj_out.ptr(),
                d,
                1.0,
            )?;
        }
        Ok(())
    }

    fn hist_ptr(&self, t: usize) -> *mut c_void {
        self.ws.hist.at::<u16>(t * self.ws.m_max * self.cfg.hidden) as *mut c_void
    }

    fn loop_mix(&self, depth: usize, m: usize, loop_idx: Option<usize>) -> Result<()> {
        let d = self.cfg.hidden;
        let ar = &self.w.attn_res;
        let (q, bias, extra) = match loop_idx {
            Some(lp) => {
                let r = lp.min(LOOP_TABLE - 1);
                (ar.loop_q.at::<f32>(r * d), ar.loop_b.at::<f32>(r * LOOP_TABLE), 0.0f32)
            }
            None => (ar.coda_q.as_ptr::<f32>(), ar.coda_b.as_ptr::<f32>(), 3.0f32),
        };
        unsafe {
            warpd_loop_attn_res_mix(
                self.ws.hist.ptr(),
                (self.ws.m_max * d) as i64,
                depth as i32,
                m as i32,
                d as i32,
                ar.ln_w.as_ptr(),
                ar.ln_b.as_ptr(),
                q,
                bias,
                extra,
                self.ws.h.ptr(),
                self.s(),
            );
        }
        Ok(())
    }

    fn ncm_step(&self, lp: usize, m: usize, has_prev: bool) -> Result<()> {
        let sc = &self.w.ncm[lp.min(self.w.ncm.len() - 1)];
        let ws = &self.ws;
        let d = self.cfg.hidden;
        let s = self.s();
        unsafe {
            warpd_layernorm_bf16_to_f32(ws.h.ptr(), sc.ln_w.as_ptr(), sc.ln_b.as_ptr(), ws.ncm_ln.as_ptr(), m as i32, d as i32, 1e-5, s);
        }
        self.blas.gemm_f32_nt(m, NCM_CODE_DIM, d, ws.ncm_ln.ptr(), d, sc.enc.ptr(), d, ws.ncm_z.ptr(), NCM_CODE_DIM)?;
        unsafe {
            warpd_ncm_quantize(
                ws.ncm_z.as_ptr(),
                if has_prev { ws.ncm_res.as_ptr::<f32>() } else { std::ptr::null() },
                sc.cb_norm.as_ptr(),
                sc.codebook.as_ptr(),
                NCM_NUM_CODES as i32,
                ws.ncm_q.as_ptr(),
                ws.ncm_res.as_ptr(),
                std::ptr::null_mut(),
                m as i32,
                s,
            );
        }
        self.blas.gemm_f32_nt(m, d, NCM_CODE_DIM, ws.ncm_q.ptr(), NCM_CODE_DIM, sc.dec.ptr(), NCM_CODE_DIM, ws.ncm_delta.ptr(), d)?;
        unsafe {
            warpd_ncm_apply(ws.h.ptr(), ws.ncm_delta.as_ptr(), sc.gate_tanh, m as i32, d as i32, s);
        }
        Ok(())
    }

    fn wsp_step(&self, m: usize) -> Result<()> {
        let Some((down, up)) = &self.w.wsp else { return Ok(()) };
        let d = self.cfg.hidden;
        let ws = &self.ws;
        if m == 1 {
            // `lora_fa_add_m1_kernel` reads `x` completely into smem before updating `res`, so `h` aliases safely.
            unsafe {
                launch_lora_fa_add_m1(ws.h.ptr(), down.ptr(), up.ptr(), ws.h.ptr(), 1.0, d as i32, d as i32, 4, self.s());
            }
        } else {
            self.blas.gemm_bf16_nn(m, 4, d, ws.h.ptr(), d, down.ptr(), 4, ws.wsp_t.ptr(), 4, 0.0)?;
            self.blas.gemm_bf16_nn(m, d, 4, ws.wsp_t.ptr(), 4, up.ptr(), d, ws.h.ptr(), d, 1.0)?;
        }
        Ok(())
    }

    /// The full looped forward over `ws.h[:m]` (prelude -> T x looped core -> coda -> LM head).
    fn run_body(&self, mode: Mode, m: usize, num_loops: usize, qsa_cap: usize, compute_logits: bool) -> Result<()> {
        let d = self.cfg.hidden;
        let row_bytes = bf(m * d);
        if matches!(mode, Mode::Decode) {
            // Gather decode embeddings inside the CUDA Graph using `decode_meta[0..m]`.
            unsafe {
                warpd_embed_gather(self.decode_tok_ids_ptr(), self.w.embed.ptr(), self.ws.h.ptr(), m as i32, d as i32, self.s());
            }
        }
        for l in 0..self.cfg.core_start {
            self.run_layer(l, 0, m, mode, qsa_cap)?;
        }
        // SAFETY: hist holds LOOP_TABLE slabs of m_max rows; m <= m_max.
        unsafe { self.stream.d2d(self.hist_ptr(0), self.ws.h.ptr(), row_bytes)? };
        for lp in 0..num_loops {
            if lp > 0 {
                self.loop_mix(lp + 1, m, Some(lp))?;
            }
            unsafe {
                warpd_add_row_bcast_bf16(
                    self.ws.h.ptr(),
                    self.w.loop_step_embed.at::<u16>(lp * d) as *const c_void,
                    m as i32,
                    d as i32,
                    self.s(),
                );
            }
            for l in self.cfg.core_start..self.cfg.core_end {
                self.run_layer(l, lp, m, mode, qsa_cap)?;
            }
            self.wsp_step(m)?;
            if !self.w.ncm.is_empty() {
                self.ncm_step(lp, m, lp > 0)?;
            }
            unsafe { self.stream.d2d(self.hist_ptr(lp + 1), self.ws.h.ptr(), row_bytes)? };
        }
        if num_loops >= 1 {
            self.loop_mix(num_loops + 1, m, None)?;
        }
        for l in self.cfg.core_end..self.cfg.num_layers {
            self.run_layer(l, 0, m, mode, qsa_cap)?;
        }
        if !compute_logits {
            return Ok(());
        }
        let v = self.cfg.vocab;
        match mode {
            Mode::Decode => {
                unsafe {
                    launch_rmsnorm_zero(
                        self.ws.h.ptr(),
                        self.w.final_norm.as_ptr(),
                        self.ws.norm.ptr(),
                        m as i32,
                        d as i32,
                        self.cfg.eps,
                        self.s(),
                    );
                }
                self.blas.gemm_bf16_nt(m, v, d, self.ws.norm.ptr(), d, self.w.embed.ptr(), d, self.ws.logits.ptr(), v, 0.0)?;
            }
            Mode::Prefill { .. } => {
                unsafe {
                    launch_rmsnorm_zero(
                        self.ws.h.at::<u16>((m - 1) * d) as *const c_void,
                        self.w.final_norm.as_ptr(),
                        self.ws.norm.ptr(),
                        1,
                        d as i32,
                        self.cfg.eps,
                        self.s(),
                    );
                }
                self.blas.gemm_bf16_nt(1, v, d, self.ws.norm.ptr(), d, self.w.embed.ptr(), d, self.ws.logits.ptr(), v, 0.0)?;
            }
        }
        Ok(())
    }

    fn check_loops(&self, num_loops: usize) -> Result<()> {
        if num_loops == 0 || num_loops > self.cfg.max_loops {
            bail!("num_loops={num_loops} unsupported (engine sized for 1..={} loops; raise --max-loops)", self.cfg.max_loops);
        }
        Ok(())
    }

    fn embed_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let n = tokens.len();
        for (dst, &t) in self.ws.h_tok.as_mut_slice()[..n].iter_mut().zip(tokens) {
            if t as usize >= self.cfg.vocab {
                bail!("token id {t} out of range");
            }
            *dst = t as i32;
        }
        // SAFETY: n <= m_max rows of pinned staging / device ids.
        unsafe { self.stream.h2d(self.ws.tok_ids.ptr(), self.ws.h_tok.as_ptr() as *const c_void, 4 * n)? };
        unsafe {
            warpd_embed_gather(self.ws.tok_ids.as_ptr(), self.w.embed.ptr(), self.ws.h.ptr(), n as i32, self.cfg.hidden as i32, self.s());
        }
        Ok(())
    }

    /// Host view of the logits produced by the most recent forward (`rows x vocab` BF16 bits).
    pub fn last_logits(&self, rows: usize) -> &[u16] {
        &self.ws.h_logits.as_slice()[..rows * self.cfg.vocab]
    }

    /// Copy `rows` of `[B, vocab]` BF16 logits to pinned host staging and synchronize the stream.
    pub fn fetch_logits(&mut self, rows: usize) -> Result<&[u16]> {
        let v = self.cfg.vocab;
        // SAFETY: rows <= max_seqs rows of the logits workspace and pinned mirror.
        unsafe { self.stream.d2h(self.ws.h_logits.as_ptr() as *mut c_void, self.ws.logits.ptr(), bf(rows * v))? };
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("forward")?;
        Ok(&self.ws.h_logits.as_slice()[..rows * v])
    }

    /// Upload one row's packed `u32` grammar bitmask to its dedicated staging slice and mask
    /// `ws.logits[row]` in-place on GPU (no stream sync; safe for multiple rows per batch).
    pub fn apply_row_bitmask_gpu(&mut self, row: usize, words: &[u32]) -> Result<()> {
        if row >= self.opts.max_seqs {
            bail!("bitmask row {row} out of range (max_seqs={})", self.opts.max_seqs);
        }
        let stride = self.ws.bitmask_stride;
        let base = row * stride;
        let dst = &mut self.ws.h_bitmask.as_mut_slice()[base..base + stride];
        let n = words.len().min(stride);
        dst[..n].copy_from_slice(&words[..n]);
        if n < stride {
            dst[n..].fill(0);
        }
        let d_ptr = self.ws.d_bitmask.at::<u32>(base);
        let row_logits = self.ws.logits.at::<u16>(row * self.cfg.vocab) as *mut c_void;
        // SAFETY: per-row `[base..base+stride]` slices are disjoint across rows `0..max_seqs`.
        unsafe {
            self.stream.h2d(d_ptr as *mut c_void, self.ws.h_bitmask.as_ptr().add(base) as *const c_void, 4 * stride)?;
            warpd_gpu_apply_bitmask_bf16(row_logits, d_ptr as *const u32, 1, self.cfg.vocab as i32, stride as i32, self.s());
        }
        Ok(())
    }

    /// Run fused GPU BF16 argmax over `ws.logits[0..rows]` (4*rows bytes D2H) and sync.
    pub fn gpu_argmax(&mut self, rows: usize) -> Result<&[i32]> {
        if rows == 0 || rows > self.opts.max_seqs {
            bail!("invalid gpu_argmax rows={rows}");
        }
        unsafe {
            warpd_gpu_argmax_bf16(self.ws.logits.ptr(), self.ws.d_argmax_ids.as_ptr::<i32>(), rows as i32, self.cfg.vocab as i32, self.s());
            self.stream.d2h(self.ws.h_argmax_ids.as_ptr() as *mut c_void, self.ws.d_argmax_ids.ptr(), 4 * rows)?;
        }
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("gpu_argmax")?;
        Ok(&self.ws.h_argmax_ids.as_slice()[..rows])
    }

    /// Run batched GPU BF16 top-K extraction over `ws.logits[0..rows]` (8*K*rows bytes D2H) and sync.
    pub fn gpu_topk(&mut self, rows: usize, k: usize, top_n_sigma: f32) -> Result<(&[f32], &[i32])> {
        if rows == 0 || rows > self.opts.max_seqs {
            bail!("invalid gpu_topk rows={rows}");
        }
        let k = k.clamp(1, MAX_GPU_TOPK);
        let n = rows * k;
        unsafe {
            warpd_gpu_topk_bf16(
                self.ws.logits.ptr(),
                self.ws.d_topk_vals.as_ptr::<f32>(),
                self.ws.d_topk_ids.as_ptr::<i32>(),
                rows as i32,
                self.cfg.vocab as i32,
                k as i32,
                top_n_sigma,
                self.s(),
            );
            self.stream.d2h(self.ws.h_topk_vals.as_ptr() as *mut c_void, self.ws.d_topk_vals.ptr(), 4 * n)?;
            self.stream.d2h(self.ws.h_topk_ids.as_ptr() as *mut c_void, self.ws.d_topk_ids.ptr(), 4 * n)?;
        }
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("gpu_topk")?;
        Ok((&self.ws.h_topk_vals.as_slice()[..n], &self.ws.h_topk_ids.as_slice()[..n]))
    }

    /// Run per-row GPU BF16 top-K with heterogeneous `top_n_sigma` values, one D2H + one sync.
    pub fn gpu_topk_per_row(&mut self, rows: usize, k: usize, want: &[bool], sigmas: &[f32]) -> Result<(&[f32], &[i32])> {
        if rows == 0 || rows > self.opts.max_seqs || want.len() < rows || sigmas.len() < rows {
            bail!("invalid gpu_topk_per_row rows={rows}");
        }
        let k = k.clamp(1, MAX_GPU_TOPK);
        let v = self.cfg.vocab;
        let n = rows * k;
        unsafe {
            for r in 0..rows {
                if !want[r] {
                    continue;
                }
                warpd_gpu_topk_bf16(
                    self.ws.logits.at::<u16>(r * v) as *const c_void,
                    self.ws.d_topk_vals.at::<f32>(r * k),
                    self.ws.d_topk_ids.at::<i32>(r * k),
                    1,
                    v as i32,
                    k as i32,
                    sigmas[r],
                    self.s(),
                );
            }
            self.stream.d2h(self.ws.h_topk_vals.as_ptr() as *mut c_void, self.ws.d_topk_vals.ptr(), 4 * n)?;
            self.stream.d2h(self.ws.h_topk_ids.as_ptr() as *mut c_void, self.ws.d_topk_ids.ptr(), 4 * n)?;
        }
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("gpu_topk_per_row")?;
        Ok((&self.ws.h_topk_vals.as_slice()[..n], &self.ws.h_topk_ids.as_slice()[..n]))
    }

    /// Run single-row GPU BF16 top-K on `ws.logits[row]` (used for rare no-tools argmax collision).
    pub fn gpu_topk_row(&mut self, row: usize, k: usize, top_n_sigma: f32) -> Result<(&[f32], &[i32])> {
        if row >= self.opts.max_seqs {
            bail!("invalid gpu_topk_row row={row}");
        }
        let k = k.clamp(1, MAX_GPU_TOPK);
        let v = self.cfg.vocab;
        unsafe {
            warpd_gpu_topk_bf16(
                self.ws.logits.at::<u16>(row * v) as *const c_void,
                self.ws.d_topk_vals.as_ptr::<f32>(),
                self.ws.d_topk_ids.as_ptr::<i32>(),
                1,
                v as i32,
                k as i32,
                top_n_sigma,
                self.s(),
            );
            self.stream.d2h(self.ws.h_topk_vals.as_ptr() as *mut c_void, self.ws.d_topk_vals.ptr(), 4 * k)?;
            self.stream.d2h(self.ws.h_topk_ids.as_ptr() as *mut c_void, self.ws.d_topk_ids.ptr(), 4 * k)?;
        }
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("gpu_topk_row")?;
        Ok((&self.ws.h_topk_vals.as_slice()[..k], &self.ws.h_topk_ids.as_slice()[..k]))
    }
    /// Advance `B` sequences by one token leaving `[B, vocab]` BF16 logits on-device (no D2H / sync).
    /// Returns the device pointer to `ws.logits` for direct GPU argmax / top-k sampling or deferred `fetch_logits`.
    pub fn decode_step_device(
        &mut self,
        slot_ids: &[u32],
        tokens: &[u32],
        positions: &[u32],
        num_loops: usize,
    ) -> Result<*const c_void> {
        let b = slot_ids.len();
        let b_max = self.opts.max_seqs;
        if b == 0 || b > b_max || tokens.len() != b || positions.len() != b {
            bail!("invalid decode batch (B={b})");
        }
        self.check_loops(num_loops)?;
        for &t in tokens {
            if t as usize >= self.cfg.vocab {
                bail!("token id {t} out of range");
            }
        }
        if self.decode_meta_unsynced >= DECODE_META_RING - 1 {
            self.stream.synchronize()?;
            self.decode_meta_unsynced = 0;
        }
        let stride = 3 * b_max;
        let ring_off = self.decode_meta_ring * stride;
        self.decode_meta_ring = (self.decode_meta_ring + 1) % DECODE_META_RING;
        self.decode_meta_unsynced += 1;
        {
            let dst = &mut self.ws.h_decode_meta.as_mut_slice()[ring_off..ring_off + stride];
            for i in 0..b {
                dst[i] = tokens[i] as i32;
                dst[b_max + i] = slot_ids[i] as i32;
                dst[2 * b_max + i] = positions[i] as i32;
            }
        }
        // SAFETY: single async H2D of one ring slot (`3 * max_seqs` i32s) into `ws.decode_meta`.
        unsafe {
            let src = self.ws.h_decode_meta.as_ptr().add(ring_off) as *const c_void;
            self.stream.h2d(self.ws.decode_meta.ptr(), src, 4 * stride)?;
        }
        let max_pos = *positions.iter().max().unwrap() as usize;
        let cap = qsa_cap_for_pos(self.w.qsa_enabled, self.opts.qsa_min_ctx, self.qsa_k_sel, max_pos);
        if cap > self.qsa_cap_max {
            bail!("QSA score capacity {cap} exceeds workspace {}", self.qsa_cap_max);
        }
        let key = (b, num_loops, cap);
        if !self.opts.use_cuda_graph {
            self.run_body(Mode::Decode, b, num_loops, cap, true)?;
        } else {
            match self.graphs.get(&key).map(|g| g.is_some()) {
                Some(true) => self.graphs[&key].as_ref().expect("captured graph").launch(&self.stream)?,
                Some(false) => {
                    // Second encounter: capture (warm-up already ran eagerly), then replay.
                    self.stream.synchronize()?;
                    self.decode_meta_unsynced = 0;
                    let g = {
                        let this = &*self;
                        CudaGraph::capture(&this.stream, || this.run_body(Mode::Decode, b, num_loops, cap, true))?
                    };
                    g.launch(&self.stream)?;
                    self.graphs.insert(key, Some(g));
                }
                None => {
                    self.run_body(Mode::Decode, b, num_loops, cap, true)?;
                    self.graphs.insert(key, None);
                }
            }
        }
        Ok(self.ws.logits.ptr() as *const c_void)
    }

    /// Advance `B` sequences by one token (`decode_step_batch`); returns `[B, vocab]` BF16 logits.
    /// Callers must have reserved KV pages for `positions[i] + 1`.
    pub fn decode_step(&mut self, slot_ids: &[u32], tokens: &[u32], positions: &[u32], num_loops: usize) -> Result<&[u16]> {
        let b = slot_ids.len();
        self.decode_step_device(slot_ids, tokens, positions, num_loops)?;
        self.fetch_logits(b)
    }

    /// Intermediate prefill chunk (`end_c < total_len`): updates paged KV + DeltaNet state and
    /// skips `final_norm`, `lm_head` (1.27 GB read), and logits D2H.
    pub fn prefill_chunk_no_logits(&mut self, slot: u32, pos0: usize, tokens: &[u32], num_loops: usize) -> Result<()> {
        let l = tokens.len();
        if l == 0 {
            bail!("Empty prefill chunk");
        }
        if l == 1 {
            self.decode_step_device(&[slot], tokens, &[pos0 as u32], num_loops)?;
            self.stream.synchronize()?;
            self.decode_meta_unsynced = 0;
            return check_last("prefill_chunk");
        }
        if l > self.ws.m_max {
            bail!("prefill chunk {l} exceeds workspace rows {}", self.ws.m_max);
        }
        self.check_loops(num_loops)?;
        self.embed_tokens(tokens)?;
        self.ws.h_scalars.as_mut_slice()[0] = slot as i32;
        self.ws.h_scalars.as_mut_slice()[1] = pos0 as i32;
        // SAFETY: two i32 scalars in both buffers.
        unsafe { self.stream.h2d(self.ws.pf_scalars.ptr(), self.ws.h_scalars.as_ptr() as *const c_void, 8)? };
        self.run_body(Mode::Prefill { slot: slot as usize, pos0 }, l, num_loops, 0, false)?;
        self.stream.synchronize()?;
        self.decode_meta_unsynced = 0;
        check_last("prefill_chunk")
    }

    /// Final prefill chunk leaving `[1, vocab]` BF16 logits on-device (no D2H / sync).
    pub fn prefill_chunk_device(&mut self, slot: u32, pos0: usize, tokens: &[u32], num_loops: usize) -> Result<*const c_void> {
        let l = tokens.len();
        if l == 0 {
            bail!("Empty prefill chunk");
        }
        if l == 1 {
            return self.decode_step_device(&[slot], tokens, &[pos0 as u32], num_loops);
        }
        if l > self.ws.m_max {
            bail!("prefill chunk {l} exceeds workspace rows {}", self.ws.m_max);
        }
        self.check_loops(num_loops)?;
        self.embed_tokens(tokens)?;
        self.ws.h_scalars.as_mut_slice()[0] = slot as i32;
        self.ws.h_scalars.as_mut_slice()[1] = pos0 as i32;
        // SAFETY: two i32 scalars in both buffers.
        unsafe { self.stream.h2d(self.ws.pf_scalars.ptr(), self.ws.h_scalars.as_ptr() as *const c_void, 8)? };
        self.run_body(Mode::Prefill { slot: slot as usize, pos0 }, l, num_loops, 0, true)?;
        Ok(self.ws.logits.ptr() as *const c_void)
    }

    /// Prefill `tokens` into `slot` starting at `pos0` (`prefill_chunk_into_slot`); returns the
    /// last token's `[vocab]` logits. Single-token chunks reuse the exact batched decode path.
    pub fn prefill_chunk(&mut self, slot: u32, pos0: usize, tokens: &[u32], num_loops: usize) -> Result<&[u16]> {
        self.prefill_chunk_device(slot, pos0, tokens, num_loops)?;
        self.fetch_logits(1)
    }
    pub fn vram_report(&self) -> Result<(f64, f64)> {
        let (free, total) = mem_info()?;
        let gib = (1u64 << 30) as f64;
        Ok(((total - free) as f64 / gib, total as f64 / gib))
    }

    pub fn num_graphs(&self) -> usize {
        self.graphs.values().filter(|g| g.is_some()).count()
    }
}
