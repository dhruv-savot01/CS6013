#!/usr/bin/env python3
"""Turn correct bf16 traces into "commit when you have it" training sequences.

For each correct, finished trace: find the first place in the thinking where the final answer is stated,
cut the thinking at the end of that line, and keep the model's own closing (</think> + written answer).
Training on these with plain cross-entropy teaches stopping at the answer instead of re-verifying.

A statement is the answer string (the model's boxed answer, or the reference answer) preceded within 40
characters by "=", "is", "answer", "\\boxed{" or "get", or ending its line. Guards against cutting at an
intermediate value that happens to match: short answers (under 2 characters) need "answer"/"boxed", and the
cut may not land in the first 15% of the thinking.

    python scripts/concise/build_trimmed.py --out ~/cs6013_work/concise/trimmed.pt
"""
import argparse
import glob
import os
import random
import re

import torch
from transformers import AutoTokenizer

W = os.path.expanduser("~/cs6013_work/concise")
STRONG = re.compile(r"(answer|boxed)", re.I)
WEAK = re.compile(r"(=|\bis\b|answer|boxed\{|\bget\b|\bgives?\b)", re.I)


def first_statement(think, cands):
    best = None
    for s in cands:
        if not s or len(s) > 60:
            continue
        pat = re.escape(s)
        if re.fullmatch(r"-?\d+", s):
            pat = rf"(?<![\d.]){pat}(?![\d.])"
        for m in re.finditer(pat, think):
            before = think[max(0, m.start() - 40):m.start()]
            line_end = think.find("\n", m.end())
            line_end = len(think) if line_end < 0 else line_end
            ends_line = think[m.end():line_end].strip(" $.*)\\]") == ""
            ok = (STRONG.search(before) is not None) if len(s) < 2 else (WEAK.search(before) is not None or ends_line)
            if ok and m.start() >= 0.15 * len(think):
                if best is None or m.start() < best[0]:
                    best = (m.start(), line_end)
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=f"{W}/raw_*.pt")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    recs = [r for f in sorted(glob.glob(args.raw)) for r in torch.load(f, weights_only=False)["records"]]
    n_ok = [r for r in recs if r["correct"] and r["finish"] == "stop" and "</think>" in r["text"]]
    traces, kept_frac, roundtrip_bad, examples = [], [], 0, []
    orig_tok, new_tok = 0, 0
    for r in n_ok:
        text = r["text"]
        i = text.index("</think>")
        think, closing = text[:i], text[i:]
        hit = first_statement(think, [r["pred"], r["gold"]])
        if hit is None:
            continue
        start, cut = hit
        trail = think[len(think.rstrip()):]
        new_think = think[:cut].rstrip() + trail
        comp = new_think + closing
        ids_full = tok(text, add_special_tokens=False).input_ids
        if ids_full != [t for t in r["ids"] if t != eos]:
            roundtrip_bad += 1
        c_ids = tok(comp, add_special_tokens=False).input_ids + [eos]
        ids = list(r["prompt_ids"]) + c_ids
        traces.append({"ids": torch.tensor(ids, dtype=torch.int32), "prompt_len": len(r["prompt_ids"]),
                       "orig_completion_tokens": len(r["ids"]), "new_completion_tokens": len(c_ids)})
        kept_frac.append(len(new_think) / max(len(think), 1))
        orig_tok += len(r["ids"])
        new_tok += len(c_ids)
        if len(examples) < 400:
            examples.append((think[max(0, start - 300):cut], think[cut:cut + 300]))
    random.Random(0).shuffle(traces)
    torch.save({"traces": traces, "source": "bf16 traces on MATH train L4-5, grader prompt/sampling, "
                "thinking cut after the first statement of the final answer"}, args.out)
    kf = sorted(kept_frac)
    print(f"records {len(recs)}, correct+finished {len(n_ok)}, trimmed {len(traces)}; "
          f"tokenizer round-trip mismatches {roundtrip_bad}")
    print(f"thinking kept: median {kf[len(kf) // 2]:.2f}, p25 {kf[len(kf) // 4]:.2f}, p75 {kf[3 * len(kf) // 4]:.2f}; "
          f"completion tokens {orig_tok / len(traces):.0f} -> {new_tok / len(traces):.0f} on average")
    for a, b in random.Random(1).sample(examples, min(6, len(examples))):
        print("=" * 80)
        print(a[-400:].replace("\n", " | "), "  <<<CUT>>>  ", b[:200].replace("\n", " | "))


if __name__ == "__main__":
    main()
