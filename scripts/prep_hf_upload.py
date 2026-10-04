#!/usr/bin/env python3
"""Stage the Midsem Hugging Face checkpoints and verify them against the evaluated models.

For each tier this:
  1. assembles ~/cs6013_work/hf_upload/24B4238-Midsem-Compression<T>-Submission01/ with only the
     files decompress.py needs: compressed.pt plus config/tokenizer sidecars. There is no README,
     code or logs, per updated_instructions.pdf section 2.2.
     * 40% and 10% are the evaluated artifacts as they are.
     * 20% is the evaluated rev-3 checkpoint with the distilled rank-8 adapter packed in, using
       the submission's own compression/adapter.py.
  2. runs that tier's Midsem decompress.py on it;
  3. compares every tensor with the dense model that was evaluated with vLLM.

    python scripts/prep_hf_upload.py [40 20 10]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path.home() / "CS6013"
W = Path.home() / "cs6013_work"
PY = sys.executable
TIERS = {
    "40": {"src": W / "nl/w07_c40_sub01", "ref": W / "nl/w07_c40_sub01_hf"},
    "20": {"src": W / "nl/e20_r3", "ref": W / "nl/e20_r3_r8rev3_hf", "adapter": W / "distill/r8rev3/state.pt"},
    "10": {"src": W / "nl/t10_T1_R2", "ref": W / "nl/t10_T1_R2_hf"},
}
SKIP = {"size.txt"}


def load_dense(d: Path) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                out[k] = fh.get_tensor(k)
    return out


def stage(tier: str, cfg: dict) -> Path:
    dest = W / "hf_upload" / f"24B4238-Midsem-Compression{tier}-Submission01"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in cfg["src"].iterdir():
        if f.is_file() and f.name not in SKIP and not (f.name == "compressed.pt" and "adapter" in cfg):
            os.link(f, dest / f.name)
    if "adapter" in cfg:
        sub = ROOT / "24B4238/Midsem/Compression_20/Submission01"
        sys.path.insert(0, str(sub))
        from compression.adapter import pack_adapter
        payload = torch.load(cfg["src"] / "compressed.pt", map_location="cpu", weights_only=False)
        st = torch.load(cfg["adapter"], map_location="cpu")
        nbytes = pack_adapter(payload, {"rank": st["rank"], "alpha": st["alpha"], "lora": st["lora"]})
        print(f"[stage 20] packed rank-{st['rank']} step-{st['step']} adapter: {nbytes:,} B", flush=True)
        torch.save(payload, dest / "compressed.pt")
        sys.path.remove(str(sub))
    return dest


def main() -> None:
    tiers = sys.argv[1:] or list(TIERS)
    for tier in tiers:
        cfg = TIERS[tier]
        dest = stage(tier, cfg)
        print(f"\n=== tier {tier}: staged {dest}", flush=True)
        for f in sorted(dest.iterdir()):
            print(f"    {f.stat().st_size:>14,}  {f.name}")
        subprocess.run([PY, str(ROOT / "scripts/nl_size.py"), str(dest / "compressed.pt")], check=True)

        out = W / "hf_verify" / tier
        shutil.rmtree(out, ignore_errors=True)
        sub = ROOT / f"24B4238/Midsem/Compression_{tier}/Submission01"
        subprocess.run([PY, "decompress.py", "--model_name", "Qwen-3.5-4B", "--checkpoint_path", str(dest),
                        "--output_path", str(out)], cwd=sub, check=True)

        got, ref = load_dense(out), load_dense(cfg["ref"])
        missing = sorted(set(ref) - set(got))
        extra = sorted(set(got) - set(ref))
        exact, worst, worst_name, dtype_diff = 0, 0.0, "", []
        for k in sorted(set(ref) & set(got)):
            a, b = got[k], ref[k]
            if a.dtype != b.dtype:
                dtype_diff.append(f"{k}: {a.dtype} vs ref {b.dtype}")
            if a.shape == b.shape and torch.equal(a.float(), b.float()):
                exact += 1
                continue
            d = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else float("inf")
            if d > worst:
                worst, worst_name = d, k
        n = len(set(ref) & set(got))
        print(f"[verify {tier}] {exact}/{n} tensors bit-identical to the evaluated model; "
              f"worst max|diff| {worst:.3e} ({worst_name}); missing {len(missing)}, extra {len(extra)}", flush=True)
        for line in dtype_diff[:6]:
            print(f"    dtype: {line}")
        if missing or extra:
            print(f"    missing {missing[:5]} extra {extra[:5]}")
        shutil.rmtree(out, ignore_errors=True)
    print("=== PREP_OK ===")


if __name__ == "__main__":
    main()
