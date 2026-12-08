#!/usr/bin/env python3
"""Reference side of the warpd GPU parity check: replay the exact prompt ids from a
`warpd --parity-dump` JSON through the Python `WarpContinuousBatcher` (same W4A16 bundle,
paged Q4 KV, CUDA graphs, greedy sampling) and record the same per-step top-k logits.

Run ONLY on the isolated GPU 0 once it is free, e.g.:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
        python3 warpd/tools/parity_ref.py \
        --rust-dump /tmp/warpd_parity.json --out /tmp/py_parity.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import warp_engine.swarm_batcher as sb  # noqa: E402
from warp_engine.model import WarpQwen35Engine  # noqa: E402
from warp_engine.sampling import SamplingParams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", default=str(ROOT / "bundle"))
    ap.add_argument("--rust-dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--max-batch", type=int, default=16)
    args = ap.parse_args()

    dump = json.loads(Path(args.rust_dump).read_text())
    prompt_ids = [int(t) for t in dump["prompt_ids"]]
    loops = int(dump["num_loops"])
    n_tokens = len(dump["generated_ids"])
    topk = len(dump["topk_per_step"][0]) if dump["topk_per_step"] else 8

    eng = WarpQwen35Engine(
        bundle_dir=args.bundle_dir,
        precision="w4a16",
        kv_dtype="q4",
        max_ctx=2048,
        max_loops=max(3, loops),
        use_cuda_graph=True,
        enable_mmflash=False,
    )
    pci = torch.cuda.get_device_properties(0)
    print(f"[parity_ref] device: {pci.name}", flush=True)
    batcher = sb.WarpContinuousBatcher(eng, max_seqs=args.max_batch, pool_tokens=None, prefill_chunk=512, use_cuda_graph=True)
    batcher.pool.max_seq_len = args.max_ctx

    captured: list = []
    orig = sb.sample_next_token

    def recording(logits, params, state, specials, recent_tokens=None):
        v, i = torch.topk(logits.float(), topk)
        captured.append([[int(a), float(b)] for a, b in zip(i.tolist(), v.tolist())])
        return orig(logits, params, state, specials, recent_tokens=recent_tokens)

    sb.sample_next_token = recording
    greedy = SamplingParams.from_env_defaults(temperature=0.0)

    async def run(ids, n):
        return await batcher.generate_async(ids, starts_in_think=False, num_loops=loops, max_new_tokens=n, sampling_params=greedy)

    asyncio.run(run(eng.tokenizer.encode("Hello"), 4))  # same warm-up as both servers
    captured.clear()
    t0 = time.perf_counter()
    res = asyncio.run(run(prompt_ids, n_tokens))
    batcher.stop()
    Path(args.out).write_text(json.dumps({
        "engine": "warp_engine",
        "prompt_ids": prompt_ids,
        "num_loops": loops,
        "generated_ids": res.generated_ids,
        "text": res.text,
        "topk_per_step": captured,
        "ttft_ms": res.ttft_s * 1000.0,
        "decode_tok_s": res.decode_tok_s,
        "wall_s": time.perf_counter() - t0,
    }, indent=1))
    print(f"[parity_ref] wrote {args.out}: {len(res.generated_ids)} tokens, {res.decode_tok_s:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
