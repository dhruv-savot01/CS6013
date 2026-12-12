#!/usr/bin/env python3
"""Tables from claq_bench.py. Pure Python, safe on the login node."""
import collections
import json
import math
import os
import statistics as st

ROOT = os.path.expanduser("~/cs6013_work/claq")
rows = [json.loads(line) for line in open(f"{ROOT}/bench.jsonl")]
stats = [json.loads(line) for line in open(f"{ROOT}/stats.jsonl")]

print(f"Part A: {len(stats)} matrices")
def kind(n):
    p = n.split(".")
    return ".".join(p[2:])
groups = collections.defaultdict(list)
for s in stats:
    groups[kind(s["tensor"])].append(s)
print(f"{'class':34s} {'n':>3s} {'kurt':>6s} {'max/mean':>8s} | " + " | ".join(f"S={S}: rate   zero top10" for S in (5, 7, 13)))
for k in sorted(groups):
    g = groups[k]
    cells = []
    for S in (5, 7, 13):
        v = [x[f"S{S}"] for x in g]
        share = [x["top10_share"] for x in v if x["top10_share"] is not None]
        cells.append(f"{st.mean(x['rate'] for x in v):10.2e} {st.mean(x['zero_cols'] for x in v):5.2f} {st.mean(share) if share else float('nan'):5.2f}")
    print(f"{k:34s} {len(g):3d} {st.mean(x['kurtosis'] for x in g):6.2f} {st.mean(x['max_over_mean'] for x in g):8.1f} | " + " | ".join(cells))
all_v = {S: [x[f"S{S}"] for x in stats] for S in (5, 7, 13)}
for S, v in all_v.items():
    share = [x["top10_share"] for x in v if x["top10_share"] is not None]
    print(f"all S={S}: mean rate {st.mean(x['rate'] for x in v):.2e}, mean columns with none {st.mean(x['zero_cols'] for x in v):.3f}, "
          f"median top-10% column share {st.median(share):.3f} over {len(share)} matrices, {sum(x['rate'] == 0 for x in v)} matrices have none")

print("\nOutlier rank vs GPTQ's cost per column (Spearman)")
for r in rows:
    if r["arm"] == "corr":
        print(f"{r['tensor']:38s} columns with an outlier S=5 {r['nonzero_S5']:.2f}, S=13 {r['nonzero_S13']:.3f}; "
              f"rho(R,d) S=5 {r['rho_d_S5']:+.3f}, S=13 {r['rho_d_S13']:+.3f}; rho(R,Hjj) S=5 {r['rho_Hjj_S5']:+.3f}; d p95/p50 {r['d_p95_over_p50']:.2f}")

by = collections.defaultdict(dict)
for r in rows:
    if r["arm"] != "corr":
        by[r["tensor"]][r["arm"]] = r
tensors = list(by)


def curve(t, base):
    pts = sorted((v["bpw"], math.log(v["hw"])) for a, v in by[t].items() if a.startswith(base + "@"))
    return pts


def interp(pts, x):
    if x < pts[0][0] or x > pts[-1][0]:
        return None
    for (a, ya), (b, yb) in zip(pts, pts[1:]):
        if a <= x <= b:
            return ya + (yb - ya) * (x - a) / (b - a)
    return pts[-1][1]


def ratio(t, arm, base, field="bpw"):
    r = by[t].get(arm)
    if r is None or field not in r:
        return None
    y = interp(curve(t, base), r[field])
    return None if y is None else math.exp(math.log(r["hw"]) - y)


def geo(xs):
    xs = [x for x in xs if x is not None]
    return math.exp(st.mean(math.log(x) for x in xs)) if xs else float("nan"), (min(xs), max(xs), len(xs)) if xs else (0, 0, 0)


arms = sorted({a for t in tensors for a in by[t] if "@" not in a}) + sorted({a for t in tensors for a in by[t] if a.startswith("ecsq_cw")})
print("\nError relative to ECSQ+GPTQ at the same true size; below 1 means better. Geometric mean over tensors.")
print(f"{'arm':16s} {'label':>6s} {'real':>6s} {'ec':>6s} | {'real/ecsq':>9s} {'min':>5s} {'max':>5s} {'real/rht':>9s} {'real/lut':>9s} | {'ec/ecsq':>8s} {'ec/rht':>7s} {'ec/lut':>7s}")
for a in arms:
    rs = [by[t][a] for t in tensors if a in by[t]]
    if not rs:
        continue
    lab = st.mean(r.get("label", float("nan")) for r in rs)
    real = st.mean(r["bpw"] for r in rs)
    ec = st.mean(r.get("bpw_ec", float("nan")) for r in rs)
    m, (lo, hi, _) = geo([ratio(t, a, "ecsq") for t in tensors])
    rr, _ = geo([ratio(t, a, "ecsq_rht") for t in tensors])
    rl, _ = geo([ratio(t, a, "ecsq_lut_rht") for t in tensors])
    e1, _ = geo([ratio(t, a, "ecsq", "bpw_ec") for t in tensors])
    e2, _ = geo([ratio(t, a, "ecsq_rht", "bpw_ec") for t in tensors])
    e3, _ = geo([ratio(t, a, "ecsq_lut_rht", "bpw_ec") for t in tensors])
    print(f"{a:16s} {lab:6.2f} {real:6.2f} {ec:6.2f} | {m:9.3f} {lo:5.2f} {hi:5.2f} {rr:9.3f} {rl:9.3f} | {e1:8.3f} {e2:7.3f} {e3:7.3f}")

print("\nBaselines against each other at 1.5 / 2.25 / 3.25 b/w (relative to ecsq)")
for x in (1.5, 2.25, 3.25):
    for b in ("ecsq_rht", "ecsq_lut_rht"):
        vals = []
        for t in tensors:
            y0, y1 = interp(curve(t, "ecsq"), x), interp(curve(t, b), x)
            if y0 is not None and y1 is not None:
                vals.append(math.exp(y1 - y0))
        print(f"  {b:14s} @{x}: {geo(vals)[0]:.3f}")

print("\nPer tensor, key arms against the matching submission baseline")
for a, base in (("f3.24/o13", "ecsq_rht"), ("f3.24/o5", "ecsq_rht"), ("f3.24/rand", "ecsq_rht"), ("f3.24/dj", "ecsq_rht"), ("km3", "ecsq_rht"),
                ("km3_rs", "ecsq_rht"), ("km3_rht", "ecsq_rht"), ("f2.24/o13", "ecsq_lut_rht"), ("mix1.5/o5", "ecsq_lut_rht"), ("ecsq_cw@3.25", "ecsq"), ("ecsq_cw_rht@3.25", "ecsq_rht"), ("ecsq_cw@1.5", "ecsq")):
    print(f"{a:18s} vs {base:13s} " + " ".join(f"{(ratio(t, a, base) or float('nan')):5.2f}" for t in tensors))
print("order:", " ".join(t.replace("layers.", "").replace(".mlp", "").replace(".self_attn", "").replace(".linear_attn", "").replace("_proj", "") for t in tensors))
