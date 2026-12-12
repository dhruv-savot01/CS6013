#!/usr/bin/env python3
"""Every 20% / 10% model evaluated after the midterm (plus the midterm submissions and bf16) on every dataset and
decoding setting we have. Cells: problems solved (mean over samples per problem) / total; '-' = not run.
TA = grader settings (T 1, top-p .95, top-k 20, presence 1.5, 32k; all grader-protocol samples pooled: g_ + g_conf_).
GrG = greedy with the grader prompt (gr_). G = greedy with the course-harness prompt, pre-midterm settings (fin_)."""
import json, os
from collections import defaultdict
V = "evaluation/results/vllm/"

def score(files):
    per = defaultdict(list)
    for f in files:
        if os.path.exists(V + f):
            for p in json.load(open(V + f))["predictions"]:
                per[p["example_id"].split("#")[0]].append(p["correct"])
    return sum(sum(v) / len(v) for v in per.values()) if per else None

# (label, tag used in g_/gr_ files, tag used in fin_ files or None, size %)
ROWS = [
 ("bf16 baseline", "bf16", "bf16", "100"),
 ("— 20% —", None, None, ""),
 ("Midterm 20% (c20)", "c20", None, "19.43"),
 ("concise20", "concise20", None, "19.43"),
 ("concise20long  [FINAL 20%]", "concise20long", "c20", "19.43"),
 ("concise20r16", "concise20r16", None, "19.62"),
 ("r20long_kl (600-step KL)", "r20long_kl", None, "19.43"),
 ("r20r16_kl", "r20r16_kl", None, "19.62"),
 ("curriculum full s1", "cur20_full_s1", None, "19.43"),
 ("curriculum full s2", "cur20_full_s2", None, "19.43"),
 ("curriculum full s3", "cur20_full_s3", None, "19.43"),
 ("curriculum trim s1", "cur20_trim_s1", None, "19.43"),
 ("curriculum trim s2", "cur20_trim_s2", None, "19.43"),
 ("curriculum trim s3", "cur20_trim_s3", None, "19.43"),
 ("— 10% —", None, None, ""),
 ("Midterm 10% (c10 = T1_R2)", "c10", None, "9.69"),
 ("concise10 (on c10)", "concise10", None, "9.69"),
 ("P75_R (75% kept, 100 min)", "t10_P75_R", None, "9.68"),
 ("L60B_R (attrib + late 60%)", "t10_L60B_R", None, "9.67"),
 ("P75_R400 (400 min)", "t10_P75_R400", None, "9.68"),
 ("P75_R400X (+27B traces)", "t10_P75_R400X", None, "9.68"),
 ("L60B_R400", "t10_L60B_R400", None, "9.67"),
 ("R400Xc (+215 min)", "t10_R400Xc", None, "9.68"),
 ("R400Xc8k (+215 min, 8k)", "t10_R400Xc8k", None, "9.68"),
 ("R24X400 (rank 24)", "t10_R24X400", None, "9.87"),
 ("R24X600 (rank 24, 600 min)", "t10_R24X600", None, "9.87"),
 ("R24A400 (rank 24, all 27B)", "t10_R24A400", None, "9.87"),
 ("P60_R400X (60% kept)", "t10_P60_R400X", None, "9.68"),
 ("P50_R400X (50% kept)", "t10_P50_R400X", None, "9.68"),
 ("F40_R400X (from 40% ckpt)", "t10_F40_R400X", None, "9.68"),
 ("F20A_R (from 20%, direct)", "t10_F20A_R", None, "9.68"),
 ("F20A_R400", "t10_F20A_R400", None, "9.68"),
 ("F20B_R (from 20%, gradual)", "t10_F20B_R", None, "9.68"),
 ("F20B_R400", "t10_F20B_R400", None, "9.68"),
 ("PV1b_R (PV-style)", "t10_PV1b_R", None, "9.68"),
 ("PV1b_R400", "t10_PV1b_R400", None, "9.68"),
 ("LS4k (long bf16 traces)", "t10_LS4k", None, "9.68"),
 ("LS8k", "t10_LS8k", None, "9.68"),
 ("SOUP16 (adapter soup)", "t10_SOUP16", None, "9.68"),
 ("SOUP24", "t10_SOUP24", None, "9.87"),
 ("C10a (concise on R400X)", "t10_C10a", None, "9.68"),
 ("C10b (stronger concise)", "t10_C10b", None, "9.68"),
 ("C10s (concise on SOUP16)", "t10_C10s", None, "9.68"),
 ("C10sb", "t10_C10sb", None, "9.68"),
 ("C10sc", "t10_C10sc", None, "9.68"),
 ("RFTb (RFT, lr 1e-5)", "t10_RFTb", None, "9.68"),
 ("RFTa (RFT, lr 2.5e-5)  [FINAL 10%]", "t10_RFTa", "t10", "9.68"),
]
COLS = [("TA MATH500", lambda g, f: [f"math500_g_{g}_n500s0_t1x4.json"], 500),
        ("TA AIME", lambda g, f: [f"aime2425_g_{g}_t1x4.json", f"aime2425_g_conf_{g}_t1x4.json"], 60),
        ("TA HMMTf", lambda g, f: [f"hmmt25_g_{g}_t1x4.json", f"hmmt25_g_conf_{g}_t1x4.json"], 30),
        ("TA HMMTn", lambda g, f: [f"hmmtnov25_g_{g}_t1x4.json"], 30),
        ("GrG MATH500", lambda g, f: [f"math500_gr_{g}_n500s0_t1x4.json"], 500),
        ("GrG AIME", lambda g, f: [f"aime2425_gr_{g}_t1x4.json"], 60),
        ("GrG HMMTf", lambda g, f: [f"hmmt25_gr_{g}_t1x4.json"], 30),
        ("G MATH500", lambda g, f: [f"math500_fin_{f}_n500s0_t1x4.json"] if f else [], 500),
        ("G AIME", lambda g, f: [f"aime2425_fin_{f}_t1x4.json"] if f else [], 60),
        ("G HMMTf", lambda g, f: [f"hmmt25_fin_{f}_t1x4.json"] if f else [], 30),
        ("G HMMTn", lambda g, f: [f"hmmtnov25_fin_{f}_t1x4.json"] if f else [], 30)]
print("| Model | Size % | " + " | ".join(c for c, _, _ in COLS) + " |")
print("|---|---:|" + "---:|" * len(COLS))
for label, g, f, size in ROWS:
    if g is None:
        print(f"| **{label}** |" + " |" * (len(COLS) + 1)); continue
    cells = []
    for _, fn, n in COLS:
        s = score(fn(g, f))
        cells.append("-" if s is None else (f"{s / n:.3f}" if n == 500 else f"{s:.1f}"))
    print(f"| {label} | {size} | " + " | ".join(cells) + " |")
