# warpd

Standalone native Rust + CUDA inference server for **WARP** looped hybrid architectures (**[Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)** — looped `T=1..5` Gated DeltaNet + Full Attention + QSA sparse attention + NCM pyramid).

Zero Python runtime overhead. OpenAI-compatible HTTP/SSE API (`/v1/chat/completions`, `/v1/models`, `/health`) with continuous batching, hybrid GPU/CPU radix prefix caching, CUDA Graphs, and lazy `llguidance` grammar-constrained XML tool calling.

- **Technical Report (kernel architecture, ablations & benchmarks)**: **[`TECHNICAL_REPORT.md`](https://github.com/qt715/hua-4b-experimental/blob/main/docs/TECHNICAL_REPORT.md)** (Section 12)
- **Model Weights (`v14.7`, Apache-2.0)**: **[huggingface.co/sxlvia/Hua-4B-Experimental](https://huggingface.co/sxlvia/Hua-4B-Experimental)**
- **Training & Quantization Code**: **[github.com/qt715/hua-4b-experimental](https://github.com/qt715/hua-4b-experimental)**

## Highlights

- **Looped Hybrid Core (`T=1..5`)**: Executes prelude (`L0..L7`), looped recurrent core (`L8..L23` with isolated per-loop Gated DeltaNet state slots and shared paged Q4 KV cache), and coda (`L24..L31`).
- **Custom CUDA Kernels (`csrc/`)**:
  - `warp_kernels.cu`: W4A16 Group-128 GEMV, fused RMSNorm/RoPE/SwiGLU, paged Q4 KV cache (TurboQuant FWHT-256 + Rademacher rotation + KVarN RMS scaling), QSA top-K sparse attention, and orthogonal projection.
  - `warpd_w4_tc.cu`: Zero-scratch fused W4A16 Group-128 Tensor-Core GEMM (`mma.m16n8k16`, `M=2..64`) eliminating intermediate dequant HBM traffic under concurrency.
  - `warpd_deltanet_chunk.cu`: Zero-scratch 16-token WY-representation Tensor-Core Gated DeltaNet chunk prefill.
  - `warpd_aux.cu`: `mma.m16n8k16` + `cp.async` FlashAttention-2 GQA prefill, warp-shuffle FWHT-256, `float4` NCM quantization, vectorized 128-bit W4 dequant.
  - `warpd_sampler.cu`: Fused 2-stage GPU BF16 argmax, radix-select GPU top-K (`<=128`), Chan's FP64 `top_n_sigma`, and 128-bit `llguidance` GPU bitmask application.
- **Sampling & Strict Tool Calling**: Phase-aware DRY repetition penalty, `top_k` / `min_p` / `top_n_sigma` / `adaptive_p`, and lazy two-phase `llguidance` CFG masking triggered only inside `<tool_call>...</tool_call>`.
- **Hybrid GPU/CPU Radix Prefix Cache**: Shares KV + DeltaNet checkpoints across multi-turn conversations and parallel requests.

## Verified Benchmarks (1x RTX 5090, `WARPD_CUDA_ARCH=120`)

Measured on `Hua-4B-Experimental` (`4.62 GB` W4A16 + QSA bundle, `max_ctx=131072`, default flags):

| Workload | Metric | Value |
| --- | --- | --- |
| Cold startup (`mmap` + weight load + CUDA Graphs) | Wall time / VRAM | `0.77 s` / `10.57 GiB` |
| Single-stream decode (`C=1, T=1`) | Throughput / TTFT | `296.4 tok/s` / `20.9 ms` |
| Single-stream looped decode (`C=1, T=3`) | Throughput / TTFT | `169.1 tok/s` / `35.7 ms` |
| Concurrent looped decode (`C=16, T=3`) | Steady-state / Aggregate | `907.4 tok/s` (greedy) / `957 tok/s` (`temp=0.6`) / `818.2 tok/s` agg |
| Chunked prefill (`6.8K` tokens, `T=3`) | Throughput / TTFT | `8,164.9 tok/s` / `851 ms` |
| Long-context prefill (`23K` tokens, `T=3`) | Throughput / Decode @ 23K | `6,709.9 tok/s` / `152.7 tok/s` |
| Long-context Needle retrieval (`62,122` tokens) | Exact match / VRAM | Pass / `10.58 GiB` |
| Warm multi-turn Radix cache (`3,440 / 3,451` tokens) | Hit rate / TTFT | `99.7%` / `19.4 ms` |

## Quickstart

### 1. Build

Requires Rust (2024 edition) and CUDA Toolkit (`nvcc`, `cudart`, `cublas`, `cublasLt`). Set `WARPD_CUDA_ARCH` for your GPU architecture (default `120` for Blackwell SM120; e.g., `89` for Ada, `90` for Hopper, `80` for Ampere):

```bash
WARPD_CUDA_ARCH=120 cargo build --release
```

### 2. Download `Hua-4B-Experimental` Weights

```bash
hf download sxlvia/Hua-4B-Experimental \
  --include "warp_w4a16.safetensors" \
  --include "warp_qsa.safetensors" \
  --include "warp_ncm_pyramid.safetensors" \
  --include "warp_mmflash_ncm.safetensors" \
  --include "warp_meta.json" \
  --include "tokenizer/*" \
  --local-dir ./bundle
```

### 3. Inspect & Serve

```bash
# CPU-only bundle header & geometry validation
./target/release/warpd --bundle-dir ./bundle --inspect

# Launch OpenAI-compatible HTTP/SSE server
./target/release/warpd \
  --bundle-dir ./bundle \
  --host 127.0.0.1 \
  --port 8000 \
  --max-ctx 131072 \
  --default-loops 3
```

### 4. Benchmark

```bash
./target/release/warpd \
  --bundle-dir ./bundle \
  --bench-prompt "Write a lock-free ring buffer in Rust." \
  --bench-tokens 256 \
  --bench-concurrency 1
```

## Testing

```bash
# Standalone CPU unit tests (no GPU or weights required)
CUDA_VISIBLE_DEVICES= cargo test --release

# Full CPU suite including bundle mmap, tokenizer parity, and llguidance tool grammar tests
CUDA_VISIBLE_DEVICES= WARPD_BUNDLE_DIR=./bundle cargo test --release
```

## Citation

```bibtex
@software{warpd2026,
  title   = {warpd: Native Rust + CUDA Inference Server for WARP Looped Hybrid Architectures},
  author  = {sxlvia (qt715)},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/qt715/warpd},
  license = {Apache-2.0}
}
```

## Key References

- **Gated Delta Networks** — Yang, Kautz & Hatamizadeh, ICLR 2025 (`arXiv:2412.06464`)
- **LoopUS / Ouro / MELT / Attention Residuals** — Park et al. (`arXiv:2605.11011`), Zhu et al. (`arXiv:2510.25741`), Conchello Vendrell et al. (`arXiv:2605.07721`), Kimi Team (`arXiv:2603.15031`)
- **TurboQuant & KVarN** — Zandieh et al., ICLR 2026 (`arXiv:2504.19874`), Huawei Research (`arXiv:2606.03458`)
- **Next-Concept Modeling (NCM)** — Stanford Research (`arXiv:2610.14162`)
- **LLGuidance** — Microsoft / Guidance-AI (`https://github.com/guidance-ai/llguidance`)

## License

Apache-2.0. See [LICENSE](LICENSE).
