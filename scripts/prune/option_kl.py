#!/usr/bin/env python3
"""KL cost of every (layer, option) for the 10% pruning + quantization knapsack.

An option is one way of storing one component of one layer: the MLP at (kept neurons, trellis rate), or
linear_attn.in_proj_qkv at a trellis rate. Each option comes from a single-option build (every layer stored the
same way). The cost of option o in layer l is KL(bf16 || bf16 with only that component of layer l replaced by
its build-o weights), on the held-out trace tokens of scripts/tenpct/kl_eval.py. Summing these costs over layers
is the additive model that HAWQ-style mixed-precision allocation uses (Dong et al., arXiv:2011.10680);
scripts/prune/knapsack_plan.py then picks one option per layer under the byte budget.

Workers split the (layer, option) pairs: --shard i --nshards n, one GPU each, append to --out (jsonl).

    python scripts/prune/option_kl.py --shard 0 --nshards 8 --out ~/cs6013_work/prune/option_kl.jsonl
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

NL = Path(os.path.expanduser("~/cs6013_work/nl"))
# name: (component, kept fraction, bits per stored weight, build dir)
OPTIONS = {
    "mlp_100_1.0": ("mlp", 1.00, 1.0, "t10_O_m100k2_hf"),
    "mlp_100_1.5": ("mlp", 1.00, 1.5, "t10_T1_rerun_hf"),
    "mlp_100_2.0": ("mlp", 1.00, 2.0, "t10_O_m100k4_hf"),
    "mlp_86_1.75": ("mlp", 0.86, 1.75, "t10_P86_act_hf"),
    "mlp_75_1.5": ("mlp", 0.75, 1.5, "t10_O_m75k3_hf"),
    "mlp_75_2.0": ("mlp", 0.75, 2.0, "t10_P75_act_hf"),
    "mlp_75_2.5": ("mlp", 0.75, 2.5, "t10_O_m75k5_hf"),
    "mlp_60_2.0": ("mlp", 0.60, 2.0, "t10_O_m60k4_hf"),
    "mlp_60_2.5": ("mlp", 0.60, 2.5, "t10_P60_act_hf"),
    "mlp_50_2.0": ("mlp", 0.50, 2.0, "t10_O_m50k4_hf"),
    "mlp_50_3.0": ("mlp", 0.50, 3.0, "t10_P50_act_hf"),
    "qkv_1.0": ("qkv", 1.00, 1.0, "t10_O_qkvk2_hf"),
    "qkv_1.5": ("qkv", 1.00, 1.5, "t10_T1_rerun_hf"),
    "qkv_2.0": ("qkv", 1.00, 2.0, "t10_O_qkvk4_hf"),
    # attention heads (all attention linears of the layer), equal cost: kept tensors at base rate / kept fraction;
    # "bits" here is the rate multiplier. 100% = the P75 build's attention (base rates).
    "attn_100": ("attn", 1.00, 1.0, "t10_P75_act_hf"),
    "attn_875": ("attn", 0.875, 1 / 0.875, "t10_A875_hf"),
    "attn_75": ("attn", 0.75, 1 / 0.75, "t10_A75_hf"),
    "attn_75v": ("attn", 0.75, 1 / 0.75, "t10_A75v_hf"),
    "attn_625": ("attn", 0.625, 1 / 0.625, "t10_A625_hf"),
    "attn_50": ("attn", 0.50, 2.0, "t10_A50_hf"),
}
COMP = {"mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), "qkv": ("linear_attn.in_proj_qkv",)}
ATTN = {"lin": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                "linear_attn.out_proj"),
        "full": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")}


def comp_names(comp, layer):
    if comp == "attn":
        return ATTN["lin" if hasattr(layer, "linear_attn") else "full"]
    return COMP[comp]
LAYERS = range(2, 32)  # layers 0-1 keep their boosted rate in every build

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--offset", type=int, default=1_000_000)
    ap.add_argument("--options", default="", help="comma list (default: all whose build exists)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ids = torch.load(os.path.expanduser("~/cs6013_work/calib/thinking_traces.pt"))["ids"].long()
    ids = ids[a.offset:a.offset + a.n * a.seqlen].reshape(a.n, a.seqlen)
    dev = "cuda"
    M = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16).to(dev).eval()
    layers = M.model.layers
    names = [o for o in (a.options.split(",") if a.options else OPTIONS) if (NL / OPTIONS[o][3]).exists()]
    done = set()
    if Path(a.out).exists():
        done = {(r["layer"], r["option"]) for r in map(json.loads, open(a.out))}
    jobs = []
    for o in names:
        comp = OPTIONS[o][0]
        for li in LAYERS:
            if comp == "qkv" and not hasattr(layers[li], "linear_attn"):
                continue
            jobs.append((li, o))
    jobs = [j for j in jobs[a.shard::a.nshards] if j not in done]
    print(f"[optkl] shard {a.shard}/{a.nshards}: {len(jobs)} (layer, option) pairs", flush=True)

    with torch.inference_mode():
        ref = [M.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1] for i in range(a.n)]

        def kl_now():
            tot, n = 0.0, 0
            for i in range(a.n):
                hs = M.model(input_ids=ids[i:i + 1].to(dev)).last_hidden_state[0, :-1]
                for c in range(0, hs.shape[0], 512):
                    lt = F.log_softmax(M.lm_head(ref[i][c:c + 512]).float(), -1)
                    ls = F.log_softmax(M.lm_head(hs[c:c + 512]).float(), -1)
                    tot += float((lt.exp() * (lt - ls)).sum())
                    n += lt.shape[0]
            return tot / n

        handles = {}
        for li, o in jobs:
            comp, keep, bits, build = OPTIONS[o]
            if build not in handles:
                handles[build] = [safe_open(str(f), "pt", device="cpu") for f in sorted((NL / build).glob("*.safetensors"))]
            saved = []
            for lname in comp_names(comp, layers[li]):
                key = f"model.language_model.layers.{li}.{lname}.weight"
                w = next(h.get_tensor(key) for h in handles[build] if key in h.keys())
                mod = layers[li].get_submodule(lname)
                saved.append((mod, mod.weight.data.clone()))
                mod.weight.data.copy_(w.to(dev, mod.weight.dtype))
            kl = kl_now()
            for mod, w0 in saved:
                mod.weight.data.copy_(w0)
            n_par = sum(layers[li].get_submodule(l).weight.numel() for l in comp_names(comp, layers[li]))
            rec = dict(layer=li, option=o, comp=comp, keep=keep, bits=bits, kl=kl,
                       bytes=n_par * keep * bits / 8)
            print(f"[optkl] L{li} {o}: KL {kl:.5f}", flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
