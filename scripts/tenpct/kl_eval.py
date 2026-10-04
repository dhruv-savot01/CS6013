#!/usr/bin/env python3
"""KL(bf16 || student) and top-1 agreement on held-out bf16 thinking-trace
tokens (MetaMathQA-train questions; tokens past the GPTQ calibration window).

    python scripts/tenpct/kl_eval.py --student <restored_hf_dir> [--n 32]
"""
import argparse, json, os, sys
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--student", required=True)
ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B")
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--offset", type=int, default=1_000_000)
ap.add_argument("--out", default="")
a = ap.parse_args()
ids = torch.load(os.path.expanduser("~/cs6013_work/calib/thinking_traces.pt"))["ids"].long()
ids = ids[a.offset:a.offset + a.n * a.seqlen].reshape(a.n, a.seqlen)
dev = "cuda"
T = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16).to(dev).eval()
S = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16).to(dev).eval()
kl_sum, agree, n, nll_s, nll_t = 0.0, 0, 0, 0.0, 0.0
with torch.inference_mode():
    for i in range(a.n):
        x = ids[i:i + 1].to(dev)
        ht = T.model(input_ids=x).last_hidden_state[0, :-1]
        hs = S.model(input_ids=x).last_hidden_state[0, :-1]
        y = x[0, 1:]
        for c in range(0, ht.shape[0], 512):
            lt = F.log_softmax(T.lm_head(ht[c:c + 512]).float(), -1)
            ls = F.log_softmax(S.lm_head(hs[c:c + 512]).float(), -1)
            kl_sum += float((lt.exp() * (lt - ls)).sum())
            agree += int((lt.argmax(-1) == ls.argmax(-1)).sum())
            nll_s -= float(ls.gather(1, y[c:c + 512, None]).sum())
            nll_t -= float(lt.gather(1, y[c:c + 512, None]).sum())
            n += lt.shape[0]
r = dict(student=a.student, tokens=n, kl=round(kl_sum / n, 5), top1_agree=round(agree / n, 4),
         nll_student=round(nll_s / n, 4), nll_teacher=round(nll_t / n, 4))
print("KL_RESULT", json.dumps(r), flush=True)
if a.out:
    open(a.out, "a").write(json.dumps(r) + "\n")
