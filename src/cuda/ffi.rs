//! Raw FFI declarations: CUDA runtime, cuBLAS, every `extern "C"` launcher in
//! `warp_engine/csrc/warp_launchers.h`, and the warpd auxiliary kernels (`csrc/warpd_aux.h`).
#![allow(non_camel_case_types, clippy::too_many_arguments, dead_code)]

use std::ffi::{c_char, c_int, c_void};

pub type cudaError_t = c_int;
pub type cudaStream_t = *mut c_void;
pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub type cublasHandle_t = *mut c_void;
pub type cublasStatus_t = c_int;

pub const CUDA_SUCCESS: cudaError_t = 0;
pub const CUDA_MEMCPY_H2D: c_int = 1;
pub const CUDA_MEMCPY_D2H: c_int = 2;
pub const CUDA_MEMCPY_D2D: c_int = 3;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;
pub const CUDA_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_DEFAULT_MATH: c_int = 0;

unsafe extern "C" {
    // ---------------- CUDA runtime ----------------
    pub fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t;
    pub fn cudaSetDevice(device: c_int) -> cudaError_t;
    pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaFree(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: c_int, device: c_int) -> cudaError_t;
    pub fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> cudaError_t;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaMemsetAsync(ptr: *mut c_void, value: c_int, count: usize, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamCreateWithFlags(stream: *mut cudaStream_t, flags: u32) -> cudaError_t;
    pub fn cudaStreamDestroy(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> cudaError_t;
    pub fn cudaStreamEndCapture(stream: cudaStream_t, graph: *mut cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> cudaError_t;
    pub fn cudaGraphLaunch(exec: cudaGraphExec_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t;
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaGetErrorString(err: cudaError_t) -> *const c_char;
    pub fn cudaDeviceSynchronize() -> cudaError_t;

    // ---------------- cuBLAS ----------------
    pub fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t;
    pub fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t;
    pub fn cublasSetStream_v2(handle: cublasHandle_t, stream: cudaStream_t) -> cublasStatus_t;
    pub fn cublasSetWorkspace_v2(handle: cublasHandle_t, workspace: *mut c_void, bytes: usize) -> cublasStatus_t;
    pub fn cublasSetMathMode(handle: cublasHandle_t, mode: c_int) -> cublasStatus_t;
    pub fn cublasGemmEx(
        handle: cublasHandle_t,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> cublasStatus_t;

    // ---------------- warp_launchers.h ----------------
    pub fn launch_rmsnorm_zero(x: *const c_void, w: *const f32, out: *mut c_void, m: c_int, d: c_int, eps: f32, s: cudaStream_t);
    pub fn launch_rmsnorm_std(x: *const c_void, w: *const f32, out: *mut c_void, m: c_int, d: c_int, eps: f32, s: cudaStream_t);
    pub fn launch_add_rmsnorm_zero(
        x: *const c_void,
        res: *mut c_void,
        w: *const f32,
        out_norm: *mut c_void,
        m: c_int,
        d: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_swiglu(gate_up: *const c_void, out: *mut c_void, m: c_int, i: c_int, s: cudaStream_t);
    pub fn launch_causal_conv1d_silu_step(
        in_all: *const c_void,
        in_stride: c_int,
        conv_state: *mut c_void,
        conv_w: *const c_void,
        qkv_out: *mut c_void,
        l: c_int,
        c: c_int,
        update_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_causal_conv1d_commit(
        saved_in: *const c_void,
        conv_state: *mut c_void,
        n_acc_ptr: *const c_int,
        c: c_int,
        s: cudaStream_t,
    );
    pub fn launch_deltanet_recurrent_step(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        core_out: *mut c_void,
        l: c_int,
        write_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_deltanet_recurrent_step_bf16(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut c_void,
        core_out: *mut c_void,
        l: c_int,
        write_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_deltanet_commit_step(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        n_acc_ptr: *const c_int,
        s: cudaStream_t,
    );
    pub fn launch_rmsnorm_gated(
        core_out: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        norm_w: *const f32,
        out: *mut c_void,
        l: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_qkv_rope_kvwrite_bf16(
        qkv: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        inv_freq: *const f32,
        pos_ptr: *const c_int,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        melt_k: *mut c_void,
        melt_v: *mut c_void,
        melt_g: f32,
        l: c_int,
        write_kv: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_qkv_rope_kvwrite_q8(
        qkv: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        inv_freq: *const f32,
        pos_ptr: *const c_int,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        k_cache_q8: *mut i8,
        k_scale: *mut f32,
        v_cache_q8: *mut i8,
        v_scale: *mut f32,
        melt_k: *mut c_void,
        melt_v: *mut c_void,
        melt_g: f32,
        l: c_int,
        write_kv: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_qkv_rope_kvwrite_q4(
        qkv: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        inv_freq: *const f32,
        signs: *const f32,
        pos_ptr: *const c_int,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        k_cache_q4: *mut u8,
        k_scale: *mut f32,
        v_cache_q4: *mut u8,
        v_scale: *mut f32,
        melt_k: *mut c_void,
        melt_v: *mut c_void,
        melt_g: f32,
        l: c_int,
        write_kv: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_flash_decode_bf16(
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        melt_k: *const c_void,
        melt_v: *const c_void,
        gate: *const c_void,
        pos_ptr: *const c_int,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out: *mut c_void,
        l: c_int,
        num_splits: c_int,
        use_melt: c_int,
        s: cudaStream_t,
    );
    pub fn launch_flash_decode_q8(
        q: *const c_void,
        k_cache_q8: *const i8,
        k_scale: *const f32,
        v_cache_q8: *const i8,
        v_scale: *const f32,
        melt_k: *const c_void,
        melt_v: *const c_void,
        gate: *const c_void,
        pos_ptr: *const c_int,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out: *mut c_void,
        l: c_int,
        num_splits: c_int,
        use_melt: c_int,
        s: cudaStream_t,
    );
    pub fn launch_flash_decode_q4(
        q: *const c_void,
        k_cache_q4: *const u8,
        k_scale: *const f32,
        v_cache_q4: *const u8,
        v_scale: *const f32,
        melt_k: *const c_void,
        melt_v: *const c_void,
        gate: *const c_void,
        signs: *const f32,
        pos_ptr: *const c_int,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out: *mut c_void,
        l: c_int,
        num_splits: c_int,
        use_melt: c_int,
        s: cudaStream_t,
    );
    pub fn launch_fp8_gemv(
        x: *const c_void,
        w_fp8: *const u8,
        scale: *const f32,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_w4a16_gemv(
        x: *const c_void,
        w_packed: *const u8,
        scales: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_commit_deltanet_batched(
        saved_pre_conv: *const c_void,
        conv_states: *mut c_void,
        saved_qkv_silu: *const c_void,
        saved_ab: *const c_void,
        all_beta_bias: *const f32,
        all_a_log: *const f32,
        all_dt_bias: *const f32,
        dn_states: *mut f32,
        active_slots: *const c_int,
        n_acc_ptr: *const c_int,
        n_active: c_int,
        k_max: c_int,
        s: cudaStream_t,
    );
    pub fn launch_overrefusal_project(h: *mut c_void, u: *const f32, strength: f32, m: c_int, d: c_int, s: cudaStream_t);
    pub fn launch_gpu_greedy_verify(
        draft_ids: *const i64,
        target_pred_ids: *const i64,
        n_acc_out: *mut c_int,
        out_tokens: *mut i64,
        pos_ptr: *mut c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_quant_fp8_rowwise(x: *const c_void, out_fp8: *mut u8, scale_out: *mut f32, m: c_int, k: c_int, s: cudaStream_t);
    pub fn launch_scale_2d_bf16(
        src: *const c_void,
        row_scale: *const f32,
        col_scale: *const f32,
        dst: *mut c_void,
        m: c_int,
        n: c_int,
        s: cudaStream_t,
    );
    pub fn launch_w4a16_dequant_bf16(
        w_packed: *const u8,
        scales: *const c_void,
        out_bf16: *mut c_void,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_lora_fa_add_m1(
        x: *const c_void,
        lora_a: *const c_void,
        lora_b: *const c_void,
        res: *mut c_void,
        scale: f32,
        k: c_int,
        n: c_int,
        r: c_int,
        s: cudaStream_t,
    );
    pub fn launch_w4a16_mlp_megakernel_m1(
        attn_out: *const c_void,
        cur_h: *mut c_void,
        post_norm_w: *const f32,
        w_gate_up: *const u8,
        s_gate_up: *const c_void,
        w_down: *const u8,
        s_down: *const c_void,
        norm_buf: *mut c_void,
        swiglu_buf: *mut c_void,
        bar: *mut c_int,
        d: c_int,
        i: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_w4a16_mlp_fused_m1(
        attn_out: *const c_void,
        cur_h: *mut c_void,
        post_norm_w: *const f32,
        w_gate_up: *const u8,
        s_gate_up: *const c_void,
        w_down: *const u8,
        s_down: *const c_void,
        norm_buf: *mut c_void,
        swiglu_buf: *mut c_void,
        d: c_int,
        i: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_w3a16_gemv_m1(
        x: *const c_void,
        w_packed: *const u32,
        scales: *const c_void,
        col_scale: *const c_void,
        out: *mut c_void,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_w3a16_dequant_bf16(
        w_packed: *const u32,
        scales: *const c_void,
        col_scale: *const c_void,
        out_bf16: *mut c_void,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );
    pub fn launch_w3a16_mlp_fused_m1(
        attn_out: *const c_void,
        cur_h: *mut c_void,
        post_norm_w: *const f32,
        w_gate_up: *const u32,
        s_gate_up: *const c_void,
        cs_gate_up: *const c_void,
        w_down: *const u32,
        s_down: *const c_void,
        cs_down: *const c_void,
        norm_buf: *mut c_void,
        swiglu_buf: *mut c_void,
        d: c_int,
        i: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_causal_conv1d_silu_batch(
        in_all: *const c_void,
        in_stride: c_int,
        conv_pool: *mut c_void,
        slot_ids: *const c_int,
        num_dn_slots: c_int,
        dn_slot_idx: c_int,
        conv_w: *const c_void,
        qkv_out: *mut c_void,
        b: c_int,
        c: c_int,
        update_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_deltanet_recurrent_batch(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        dn_pool: *mut f32,
        slot_ids: *const c_int,
        num_dn_slots: c_int,
        dn_slot_idx: c_int,
        core_out: *mut c_void,
        b: c_int,
        write_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_deltanet_recurrent_batch_bf16(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        dn_pool: *mut c_void,
        slot_ids: *const c_int,
        num_dn_slots: c_int,
        dn_slot_idx: c_int,
        core_out: *mut c_void,
        b: c_int,
        write_state: c_int,
        s: cudaStream_t,
    );
    pub fn launch_qkv_rope_kvwrite_paged_q4(
        qkv: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        inv_freq: *const f32,
        signs: *const f32,
        pos_arr: *const c_int,
        slot_ids: *const c_int,
        block_tables: *const c_int,
        max_blocks: c_int,
        f_slot: c_int,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        k_pool_q4: *mut u8,
        k_scale_pool: *mut f32,
        v_pool_q4: *mut u8,
        v_scale_pool: *mut f32,
        melt_k: *mut c_void,
        melt_v: *mut c_void,
        melt_g: f32,
        l: c_int,
        write_kv: c_int,
        is_seq_prefill: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_flash_decode_paged_q4(
        q: *const c_void,
        k_pool_q4: *const u8,
        k_scale_pool: *const f32,
        v_pool_q4: *const u8,
        v_scale_pool: *const f32,
        melt_k: *const c_void,
        melt_v: *const c_void,
        gate: *const c_void,
        signs: *const f32,
        pos_arr: *const c_int,
        slot_ids: *const c_int,
        block_tables: *const c_int,
        max_blocks: c_int,
        f_slot: c_int,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out: *mut c_void,
        b: c_int,
        num_splits: c_int,
        use_melt: c_int,
        s: cudaStream_t,
    );
    pub fn launch_dequant_paged_q4_prefix(
        k_pool_q4: *const u8,
        k_scale_pool: *const f32,
        v_pool_q4: *const u8,
        v_scale_pool: *const f32,
        block_tables: *const c_int,
        seq: c_int,
        max_blocks: c_int,
        f_slot: c_int,
        k_out: *mut c_void,
        v_out: *mut c_void,
        l: c_int,
        s: cudaStream_t,
    );
    pub fn launch_qsa_prep_and_kvwrite_paged_q8(
        q_idx_raw: *const c_void,
        k_idx_raw: *const c_void,
        hw_raw: *const c_void,
        hw_bias: *const f32,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        q_pool: *const f32,
        inv_freq: *const f32,
        pos_arr: *const c_int,
        slot_ids: *const c_int,
        block_tables: *const c_int,
        max_blocks: c_int,
        f_slot: c_int,
        q_idx_out: *mut c_void,
        hw_out: *mut f32,
        k_idx_cur: *mut c_void,
        k_idx_pool: *mut i8,
        k_idx_scale_pool: *mut f32,
        b: c_int,
        write_kv: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn launch_qsa_indexer_score_paged_q8(
        q_idx: *const c_void,
        hw: *const f32,
        k_idx_pool: *const i8,
        k_idx_scale_pool: *const f32,
        pos_arr: *const c_int,
        slot_ids: *const c_int,
        block_tables: *const c_int,
        max_blocks: c_int,
        f_slot: c_int,
        scores_out: *mut f32,
        b: c_int,
        cap_mblocks: c_int,
        sink_mblocks: c_int,
        local_mblocks: c_int,
        s: cudaStream_t,
    );
    pub fn launch_flash_decode_paged_q4_sparse(
        q: *const c_void,
        k_pool_q4: *const u8,
        k_scale_pool: *const f32,
        v_pool_q4: *const u8,
        v_scale_pool: *const f32,
        melt_k: *const c_void,
        melt_v: *const c_void,
        gate: *const c_void,
        signs: *const f32,
        pos_arr: *const c_int,
        slot_ids: *const c_int,
        block_tables: *const c_int,
        max_blocks: c_int,
        f_slot: c_int,
        sel_mblocks: *const c_int,
        k_sel: c_int,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out: *mut c_void,
        b: c_int,
        num_splits: c_int,
        use_melt: c_int,
        s: cudaStream_t,
    );

    // ---------------- warpd_aux.h ----------------
    pub fn warpd_embed_gather(ids: *const i32, table: *const c_void, out: *mut c_void, m: c_int, d: c_int, s: cudaStream_t);
    pub fn warpd_add_inplace_bf16(a: *mut c_void, b: *const c_void, n: i64, s: cudaStream_t);
    pub fn warpd_add_row_bcast_bf16(h: *mut c_void, row: *const c_void, m: c_int, d: c_int, s: cudaStream_t);
    pub fn warpd_loop_attn_res_mix(
        hist: *const c_void,
        hist_stride: i64,
        depth: c_int,
        m: c_int,
        d: c_int,
        ln_w: *const f32,
        ln_b: *const f32,
        query: *const f32,
        bias: *const f32,
        extra_last_bias: f32,
        out: *mut c_void,
        s: cudaStream_t,
    );
    pub fn warpd_layernorm_bf16_to_f32(
        x: *const c_void,
        w: *const f32,
        b: *const f32,
        out: *mut f32,
        m: c_int,
        d: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn warpd_ncm_quantize(
        z: *const f32,
        prev_res: *const f32,
        cb_norm: *const f32,
        codebook: *const f32,
        num_codes: c_int,
        q_out: *mut f32,
        next_res: *mut f32,
        ids_out: *mut i32,
        m: c_int,
        s: cudaStream_t,
    );
    pub fn warpd_ncm_apply(h: *mut c_void, delta: *const f32, gate_scale: f32, m: c_int, d: c_int, s: cudaStream_t);
    pub fn warpd_prefill_attn(
        q: *const c_void,
        k_all: *const c_void,
        v_all: *const c_void,
        o_rot: *mut c_void,
        l: c_int,
        pos0: c_int,
        s: cudaStream_t,
    );
    pub fn warpd_unrotate_gate(
        o_rot: *const c_void,
        gate: *const c_void,
        signs: *const f32,
        out: *mut c_void,
        rows: c_int,
        s: cudaStream_t,
    );
    pub fn warpd_qsa_kidx_prefill(
        k_raw: *const c_void,
        k_norm_w: *const c_void,
        q_pool: *const f32,
        inv_freq: *const f32,
        k_idx_cur: *mut c_void,
        block_row: *const i32,
        f_slot: c_int,
        k_idx_pool: *mut i8,
        k_idx_scale_pool: *mut f32,
        pos0: c_int,
        l: c_int,
        eps: f32,
        s: cudaStream_t,
    );
    pub fn warpd_topk_rows(scores: *const f32, b: c_int, cap: c_int, k: c_int, out: *mut i32, s: cudaStream_t);
    pub fn warpd_rope_inv_freq(out: *mut f32, n: c_int, theta: f32, dim: c_int, s: cudaStream_t);
    pub fn warpd_w4a16_dequant_bf16_vec(
        w_packed: *const u8,
        scales: *const c_void,
        out_bf16: *mut c_void,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );

    // ---------------- warpd_sampler.h ----------------
    pub fn warpd_gpu_argmax_bf16(logits_bf16: *const c_void, out_ids: *mut i32, b: c_int, v: c_int, s: cudaStream_t);
    pub fn warpd_gpu_topk_bf16(
        logits_bf16: *const c_void,
        out_vals: *mut f32,
        out_ids: *mut i32,
        b: c_int,
        v: c_int,
        k: c_int,
        top_n_sigma: f32,
        s: cudaStream_t,
    );
    pub fn warpd_gpu_apply_bitmask_bf16(
        logits_bf16: *mut c_void,
        bitmask: *const u32,
        b: c_int,
        v: c_int,
        bitmask_stride_u32: c_int,
        s: cudaStream_t,
    );

    // ---------------- warpd_w4_tc.h ----------------
    pub fn warpd_w4_tc(
        x: *const c_void,
        w_packed: *const u8,
        scales: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        s: cudaStream_t,
    );

    // ---------------- warpd_deltanet_chunk.h ----------------
    pub fn warpd_deltanet_chunk_prefill_bf16(
        qkv_silu: *const c_void,
        in_all: *const c_void,
        in_stride: c_int,
        beta_bias: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut c_void,
        core_out: *mut c_void,
        l: c_int,
        write_state: c_int,
        s: cudaStream_t,
    );
}
