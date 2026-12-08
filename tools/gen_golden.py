#!/usr/bin/env python3
"""Generate CPU-only golden fixtures from the Python reference (`warp_engine/openai_compat.py`,
`warp_engine/sampling.py`, HF `apply_chat_template`) for the warpd Rust test-suite.

Run with the repo venv (no GPU is touched):
    CUDA_VISIBLE_DEVICES= ../.venv/bin/python tools/gen_golden.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True  # never write __pycache__ into warp_engine/
BUNDLE = ROOT / "bundle"
WIRE = ROOT / "data" / "omp_harness_lora_v8" / "captured_omp_wire.json"
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "golden.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


compat = load_module("ref_openai_compat", ROOT / "warp_engine" / "openai_compat.py")
sampling = load_module("ref_sampling", ROOT / "warp_engine" / "sampling.py")

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(BUNDLE / "tokenizer"))
wire = json.loads(WIRE.read_text())


def strip_ids(tcs):
    return [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in tcs]


def clean_msgs_for_qwen(in_msgs):
    """Verbatim `_clean_msgs_for_qwen(flatten_lists=True)` from warp_engine/model.py."""
    out = []
    for m in in_msgs:
        fm = dict(m)
        if fm.get("role") == "developer":
            fm["role"] = "system"
        if fm.get("tool_calls"):
            norm_tcs = []
            for tc in fm["tool_calls"]:
                tc_c = dict(tc)
                fn = dict(tc_c.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        fn["arguments"] = {"raw": args} if args.strip() else {}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                tc_c["function"] = fn
                norm_tcs.append(tc_c)
            fm["tool_calls"] = norm_tcs
        if isinstance(fm.get("content"), list):
            fm["content"] = "\n".join(
                str(p.get("text", "[image]")) if isinstance(p, dict) else str(p) for p in fm["content"]
            )
        if fm.get("content") is None:
            fm["content"] = ""
        out.append(fm)
    return out


def render(msgs, tools=None, **kw):
    if tools:
        kw["tools"] = tools
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


# ---------------------------------------------------------------- chat template
tools_small = [
    {"type": "function", "function": {"name": "todo", "description": "Track tasks — ünïcode ✓", "parameters": {
        "type": "object",
        "properties": {"op": {"enum": ["init", "done"], "type": "string"}, "task": {"type": "string"}, "n": {"type": "number", "minimum": 0.5}},
        "required": ["op"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}},
]
template_cases = []


def add_case(name, msgs, tools=None, **kw):
    text = render(msgs, tools, **kw)
    template_cases.append({
        "name": name,
        "messages": msgs,
        "tools": tools,
        "kwargs": kw,
        "rendered": text,
        "ids": tok.encode(text),
    })


add_case("simple_user", [{"role": "user", "content": "Hello there"}])
add_case("thinking_off_history", [
    {"role": "system", "content": "  You are helpful.  "},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n4"},
    {"role": "user", "content": "And 3+3?"},
], enable_thinking=False)
add_case("tools_and_tool_calls", clean_msgs_for_qwen([
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "Mark the task done."},
    {"role": "assistant", "content": "Sure.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"op": "done", "task": "ship it", "n": 1.5, "flag": True, "none": None, "lst": [1, "a", {"k": "v"}], "obj": {"x": 1e-05, "y": 1e16}})}},
        {"id": "c2", "type": "function", "function": {"name": "noargs", "arguments": "{}"}},
    ]},
    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    {"role": "tool", "tool_call_id": "c2", "content": "{\"done\": true}"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "todo", "arguments": "not json"}}]},
    {"role": "tool", "content": "error: bad"},
    {"role": "user", "content": [{"type": "text", "text": "Thanks"}, {"type": "image"}]},
]), tools_small)
wire_extracted, _, _ = compat.extract_multimodal_messages(wire["messages"])
add_case("captured_omp_wire", clean_msgs_for_qwen(wire_extracted), wire["tools"], enable_thinking=True)
add_case("list_content_fast_path", [
    {"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "image"}, {"type": "text", "text": "ok?"}]},
])

# ---------------------------------------------------------------- tool-call parsing
parse_inputs = [
    "<tool_call>\n<function=todo>\n<parameter=op>\ndone\n</parameter>\n<parameter=task>\nship it\n</parameter>\n</function>\n</tool_call>",
    "I'll write it.\n\n<tool_call>\n<function=write>\n<parameter=path>\n/tmp/a.html\n</parameter>\n<parameter=content>\n<div>Vec<f32></div>\nfn main() { let a = b < c; }\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>{\"name\": \"read\", \"arguments\": {\"path\": \"x\", \"limit\": null, \"skip\": \"None\", \"content\": \"None\"}}</tool_call>",
    "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n<parameter=timeout>\n30\n</parameter>\n</tool_call>",
    "<tool_call>\n<function=todo>\n<parameter=op>\nNone\n</parameter>\n<parameter=n>\n42\n</parameter>\n<parameter=obj>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n</tool_call> trailing",
    "no tool calls here",
    "<tool_call>garbage</tool_call>",
    "<tool_call>{\"name\": \"x\", \"arguments\": \"raw-string\"}</tool_call><tool_call>\n<function=y>\n</function>\n</tool_call>",
    "<tool_call>\n<function=read>\n<parameter=path>\nünï ✓\n",
]
parse_cases = []
for s in parse_inputs:
    cleaned, tcs = compat.parse_qwen_tool_calls(s)
    parse_cases.append({"input": s, "cleaned": cleaned, "tool_calls": strip_ids(tcs)})

split_inputs = [
    "<think>\nreasoning here\n</think>\n\nThe answer.<|im_end|>",
    "reasoning without open tag</think>answer",
    "<think>thinking then tool<tool_call>\n<function=x>\n</function>\n</tool_call>",
    "plain answer",
    "  <|endoftext|>spaced  ",
]
split_cases = [{"input": s, "out": list(compat.split_think_and_content(s))} for s in split_inputs]

# ---------------------------------------------------------------- streaming parser
stream_texts = [
    ("thinking... done</think>\n\nHello <b>world</b>! <tool_call>\n<function=todo>\n<parameter=op>\ndone\n</parameter>\n</function>\n</tool_call>\nafter", True),
    ("<think>a</think>b<function=read>\n<parameter=path>\nx\n</parameter>\n</function>", False),
    ("Reasoning goes on<tool_call>\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>", True),
    ("Text with < and <thin partial and <tool and end <|im_end|>", False),
    ("emoji 🚀 and ünïcode in content", False),
]
stream_cases = []
for text, sit in stream_texts:
    ids = tok.encode(text, add_special_tokens=False)
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    p = compat.ThinkAndToolStreamParser(starts_in_think=sit)
    deltas = []
    for piece in pieces:
        deltas.extend(p.feed(piece))
    deltas.extend(p.flush())
    norm = []
    for d in deltas:
        if "tool_calls" in d:
            tc = d["tool_calls"][0]
            norm.append({"tool_calls": {"index": tc["index"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}})
        else:
            norm.append(d)
    stream_cases.append({"text": text, "starts_in_think": sit, "pieces": pieces, "deltas": norm})

# ---------------------------------------------------------------- DRY
rng = random.Random(1234)
breakers = sorted(sampling.SpecialTokenIds.from_tokenizer(tok).dry_breakers)
dry_cases = []
for case in range(40):
    n = rng.randint(2, 120)
    alphabet = rng.randint(2, 8)
    seq = [rng.randint(0, alphabet) for _ in range(n)]
    if case % 3 == 0:
        motif = [rng.randint(0, alphabet) for _ in range(rng.randint(2, 6))]
        seq = (motif * 8)[: rng.randint(4, 48)] + seq[:10] + motif * 3
    if case % 5 == 0:
        seq = [s if rng.random() > 0.1 else breakers[0] for s in seq]
    kw = dict(dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=rng.choice([1, 2, 3]), dry_penalty_last_n=rng.choice([0, 16, 1024]))
    pens = sampling.compute_dry_penalties(seq, breakers=frozenset(breakers), **kw)
    dry_cases.append({"seq": seq, **kw, "breakers": breakers, "penalties": {str(k): v for k, v in pens.items()}})

# ---------------------------------------------------------------- misc
loop_cases = []
for model, eff, loops in [("qwen35-4b-loop-run7", None, None), ("x-t1", None, None), ("x-t2", None, None), ("hua-fast", None, None),
                          ("m", "low", None), ("m", "minimal", None), ("m", "xhigh", None), ("m", "weird", None), ("m", "high", 9), ("m", None, 0)]:
    loop_cases.append({"model": model, "effort": eff, "loops": loops, "out": compat.resolve_loop_depth(model, eff, loops, 3)})
timing_cases = [{"args": a, "out": compat.format_timings(*a)} for a in [(100, 50, 123.456, 80.123, 2000.987, 10), (10, 1, 5.0, 1.0, 1.0, 0)]]
env_cases = []
for kw in [dict(), dict(temperature=0.0), dict(temperature=1.0, top_k=5), dict(temperature=0.2, code_temperature=0.9, thinking_budget=7, strict_tools=False)]:
    sp = sampling.SamplingParams.from_env_defaults(**kw)
    env_cases.append({"kwargs": kw, "params": {k: getattr(sp, k) for k in sp.__dataclass_fields__}})
extract = compat.extract_multimodal_messages([
    {"role": "developer", "content": "sys"},
    {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]},
    {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}, {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1, \"b\": null}"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "res", "name": "f"},
])[0]

kvarn = load_module("ref_kvarn", ROOT / "warp_engine" / "kvarn_kv.py")
import torch  # noqa: E402

rope = {
    "q4_signs": kvarn.make_rademacher_signs(256, seed=202604).tolist(),
    "inv_freq": (1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))).tolist(),
}
specials = sampling.SpecialTokenIds.from_tokenizer(tok)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "template_cases": template_cases,
    "parse_cases": parse_cases,
    "split_cases": split_cases,
    "stream_cases": stream_cases,
    "dry_cases": dry_cases,
    "loop_cases": loop_cases,
    "timing_cases": timing_cases,
    "env_cases": env_cases,
    "extract_case": extract,
    "rope": rope,
    "specials": {"think_start": specials.think_start, "think_end": specials.think_end, "tool_call_start": specials.tool_call_start,
                 "tool_call_end": specials.tool_call_end, "im_end": specials.im_end, "dry_breakers": sorted(specials.dry_breakers)},
}, ensure_ascii=False, indent=1))
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
