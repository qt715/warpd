#!/usr/bin/env python3
"""Compare `warpd --parity-dump` output with `tools/parity_ref.py` output (pure CPU, stdlib only).

Exit status 0 when the greedy token streams agree for at least `--min-prefix` tokens and the
step-0 (prefill) top-1 logit differs by less than `--max-logit-diff`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rust")
    ap.add_argument("python")
    ap.add_argument("--min-prefix", type=int, default=32)
    ap.add_argument("--max-logit-diff", type=float, default=0.25)
    args = ap.parse_args()
    r = json.loads(Path(args.rust).read_text())
    p = json.loads(Path(args.python).read_text())
    if r["prompt_ids"] != p["prompt_ids"]:
        print("prompt ids differ", file=sys.stderr)
        return 2
    rg, pg = r["generated_ids"], p["generated_ids"]
    n = min(len(rg), len(pg))
    first_div = next((i for i in range(n) if rg[i] != pg[i]), n)
    steps = min(len(r["topk_per_step"]), len(p["topk_per_step"]), first_div + 1)
    top1_diff, overlap = [], []
    for s in range(steps):
        rk = {t: l for t, l in r["topk_per_step"][s]}
        pk = {t: l for t, l in p["topk_per_step"][s]}
        top1_diff.append(abs(r["topk_per_step"][s][0][1] - p["topk_per_step"][s][0][1]))
        overlap.append(len(set(rk) & set(pk)) / max(1, len(pk)))
    report = {
        "tokens_compared": n,
        "identical_prefix": first_div,
        "token_agreement": sum(a == b for a, b in zip(rg, pg)) / max(1, n),
        "step0_top1_logit_diff": top1_diff[0] if top1_diff else None,
        "max_top1_logit_diff_before_divergence": max(top1_diff) if top1_diff else None,
        "mean_topk_overlap": sum(overlap) / max(1, len(overlap)),
        "rust_decode_tok_s": r.get("decode_tok_s"),
        "python_decode_tok_s": p.get("decode_tok_s"),
        "rust_ttft_ms": r.get("ttft_ms"),
        "python_ttft_ms": p.get("ttft_ms"),
    }
    print(json.dumps(report, indent=1))
    ok = first_div >= min(args.min_prefix, n) and (not top1_diff or top1_diff[0] <= args.max_logit_diff)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
