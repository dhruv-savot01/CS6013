#!/usr/bin/env python3
"""Generate grader-protocol traces on the curriculum pool (teacher Qwen3.5-27B, or the 4B student for profiling).

Pool and dev set come from build_pool.py (decontaminated against AIME 2024/2025 and HMMT Feb 2025, which are
never used here). Prompt and sampling are the grader's (grader_settings.py); answers are checked with the TA
matcher (grader_match). Work is done in chunks and appended to --out (one torch file per chunk), so a job that
dies keeps what it finished, and a rerun skips ids already done.

    python scripts/curriculum/gen_pool.py --model Qwen/Qwen3.5-27B --tp 2 --buckets medium,hard \
        --shard 0 --nshards 2 --out ~/cs6013_work/curriculum/teacher27b
"""
import argparse
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "concise"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pool", default=str(Path.home() / "cs6013_work/curriculum/pool.jsonl"))
    ap.add_argument("--buckets", default="easy,medium,hard")
    ap.add_argument("--easy-cap", type=int, default=0, help="random subset of this many easy problems (0 = all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=800)
    ap.add_argument("--seed", type=int, default=1357)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--out", required=True, help="directory for chunk files")
    ap.add_argument("--queue", action="store_true",
                    help="shared work queue: any number of workers claim fixed chunks (q_NNNN.claim, O_EXCL) of the "
                         "whole selection until none are left; --shard/--nshards are ignored")
    ap.add_argument("--stale-hours", type=float, default=8.0, help="queue: reclaim chunks claimed this long ago "
                                                                     "without a result (dead worker)")
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    from grader_settings import GRADER_SAMPLING, grader_extract_boxed, grader_match, grader_prompt

    rows = [json.loads(l) for l in open(args.pool)]
    want = set(args.buckets.split(","))
    rows = [r for r in rows if r["bucket"] in want]
    if args.easy_cap:
        easy = [r for r in rows if r["bucket"] == "easy"]
        random.Random(0).shuffle(easy)
        drop = {r["id"] for r in easy[args.easy_cap:]}
        rows = [r for r in rows if r["id"] not in drop]
    rows.sort(key=lambda r: r["id"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.queue:
        run_queue(args, rows, out)
        return
    rows = rows[args.shard::args.nshards]
    done = set()
    for f in out.glob(f"s{args.shard}_*.pt"):
        done |= {x["id"] for x in torch.load(f, weights_only=False)["records"]}
    rows = [r for r in rows if r["id"] not in done]
    print(f"[gen] {args.model} shard {args.shard}/{args.nshards}: {len(rows)} to do ({len(done)} already done)",
          flush=True)
    if not rows:
        return

    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16", max_model_len=args.max_tokens + 2048,
              gpu_memory_utilization=0.92, max_num_seqs=args.max_num_seqs, tensor_parallel_size=args.tp,
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True)
    t0 = time.time()
    for c0 in range(0, len(rows), args.chunk):
        chunk = rows[c0:c0 + args.chunk]
        convs = [[{"role": "user", "content": grader_prompt(r["problem"])}] for r in chunk]
        sp = SamplingParams(max_tokens=args.max_tokens, n=args.n_samples, seed=args.seed + args.shard * 1000 + c0,
                            **GRADER_SAMPLING)
        outs = llm.chat(convs, sp, use_tqdm=False)
        recs = []
        for r, o in zip(chunk, outs):
            for comp in o.outputs:
                fin = "</think>" in comp.text and comp.finish_reason == "stop"
                pred = grader_extract_boxed(comp.text.split("</think>")[-1]) if fin else None
                ok = bool(pred is not None and grader_match(pred, r["gold"]))
                recs.append(dict(id=r["id"], bucket=r["bucket"], source=r["source"], difficulty=r.get("difficulty"),
                                 gold=r["gold"], pred=pred, correct=ok, finish=comp.finish_reason, text=comp.text,
                                 prompt_ids=list(o.prompt_token_ids), ids=list(comp.token_ids)))
        f = out / f"s{args.shard}_{len(done) + c0:05d}.pt"
        torch.save({"records": recs, "model": args.model, "sampling": GRADER_SAMPLING,
                    "max_tokens": args.max_tokens}, f)
        n_ok = sum(x["correct"] for x in recs)
        n_len = sum(x["finish"] == "length" for x in recs)
        ntok = sum(len(x["ids"]) for x in recs)
        print(f"[gen] chunk {c0 // args.chunk}: {len(recs)} completions, {n_ok} correct, {n_len} truncated, "
              f"{ntok} tokens, {time.time() - t0:.0f}s elapsed -> {f.name}", flush=True)


def generate(llm, rows, args, seed, f):
    import torch
    from vllm import SamplingParams

    from grader_settings import GRADER_SAMPLING, grader_extract_boxed, grader_match, grader_prompt
    convs = [[{"role": "user", "content": grader_prompt(r["problem"])}] for r in rows]
    sp = SamplingParams(max_tokens=args.max_tokens, n=args.n_samples, seed=seed, **GRADER_SAMPLING)
    outs = llm.chat(convs, sp, use_tqdm=False)
    recs = []
    for r, o in zip(rows, outs):
        for comp in o.outputs:
            fin = "</think>" in comp.text and comp.finish_reason == "stop"
            pred = grader_extract_boxed(comp.text.split("</think>")[-1]) if fin else None
            ok = bool(pred is not None and grader_match(pred, r["gold"]))
            recs.append(dict(id=r["id"], bucket=r["bucket"], source=r["source"], difficulty=r.get("difficulty"),
                             gold=r["gold"], pred=pred, correct=ok, finish=comp.finish_reason, text=comp.text,
                             prompt_ids=list(o.prompt_token_ids), ids=list(comp.token_ids)))
    tmp = f.with_suffix(".tmp")
    torch.save({"records": recs, "model": args.model, "sampling": GRADER_SAMPLING, "max_tokens": args.max_tokens}, tmp)
    os.replace(tmp, f)
    return recs


def run_queue(args, rows, out):
    from vllm import LLM
    nchunk = (len(rows) + args.chunk - 1) // args.chunk
    me = f"{socket.gethostname()}:{os.environ.get('SLURM_JOB_ID', '-')}:{os.environ.get('CUDA_VISIBLE_DEVICES', '-')}"

    def claim():
        for k in range(nchunk):
            res, cl = out / f"q_{k:04d}.pt", out / f"q_{k:04d}.claim"
            if res.exists():
                continue
            if cl.exists() and time.time() - cl.stat().st_mtime > args.stale_hours * 3600:
                cl.unlink(missing_ok=True)
            try:
                fd = os.open(cl, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, me.encode())
            os.close(fd)
            return k
        return None

    k = claim()
    if k is None:
        print(f"[gen] queue: nothing left ({nchunk} chunks)", flush=True)
        return
    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16", max_model_len=args.max_tokens + 2048,
              gpu_memory_utilization=0.92, max_num_seqs=args.max_num_seqs, tensor_parallel_size=args.tp,
              limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=True)
    t0 = time.time()
    while k is not None:
        chunk = rows[k * args.chunk:(k + 1) * args.chunk]
        recs = generate(llm, chunk, args, args.seed + 7919 * k, out / f"q_{k:04d}.pt")
        print(f"[gen] {me} chunk {k}/{nchunk}: {len(recs)} completions, {sum(x['correct'] for x in recs)} correct, "
              f"{sum(x['finish'] == 'length' for x in recs)} truncated, {sum(len(x['ids']) for x in recs)} tokens, "
              f"{time.time() - t0:.0f}s", flush=True)
        k = claim()
    print(f"[gen] {me} queue drained", flush=True)


if __name__ == "__main__":
    main()
