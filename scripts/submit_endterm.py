#!/usr/bin/env python3
"""Submit the EndTerm 10% and 20% compressions.

Steps (run by the student; nothing happens without --execute):
  1. checks: the EndTerm code folders and the staged Hugging Face folders exist, nothing else is staged in git;
  2. git: add only 24B4238/EndTerm, commit with a plain message (your own git identity, no co-author trailer),
     push to origin main;
  3. Hugging Face: create the public model repos and upload the staged checkpoint folders;
  4. write the eval CSV rows (EndTerm URLs) for ~/CS6013Fall_ProjectEval/eval_endterm.sh.

    ~/CS6013/.venv/bin/python scripts/submit_endterm.py             # show what would happen
    ~/CS6013/.venv/bin/python scripts/submit_endterm.py --execute   # do it
"""
import argparse
import datetime
import subprocess
import sys
from pathlib import Path

REPO = Path.home() / "CS6013"
EVAL = Path.home() / "CS6013Fall_ProjectEval"
STAGE = Path.home() / "cs6013_work" / "hf_upload"
ROLL, LABEL = "24B4238", "EndTerm"
HF_USER, GH_USER = "DhruvSavot01", "dhruv-savot01"
NAME, EMAIL = "Dhruv Savot", "dhruvsavot01@gmail.com"
TIERS = {"20": "19.43%", "10": "9.68%"}  # size_frac by the course's measure (bytes / 2^30 / 8.0585)
MESSAGE = f"{LABEL} submissions: 20% ({TIERS['20']}), 10% ({TIERS['10']})"
PLEDGE = ('"""I hereby declare that this submission is my own work and I have not shared my code or artifacts with '
          'any other student. I understand that any violation of the honor code will result in a grade of 0 for the '
          'project."""')


def run(cmd, execute, cwd=REPO):
    print("  $", " ".join(cmd))
    if execute:
        subprocess.run(cmd, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="actually commit, push and upload")
    ap.add_argument("--skip-git", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    a = ap.parse_args()
    ex = a.execute
    print(f"mode: {'EXECUTE' if ex else 'dry run (pass --execute to do it)'}")

    # 1. checks
    folders = {t: REPO / ROLL / LABEL / f"Compression_{t}" / "Submission01" for t in TIERS}
    stages = {t: STAGE / f"{ROLL}-{LABEL}-Compression{t}-Submission01" for t in TIERS}
    for t in TIERS:
        for need in ("compress.py", "decompress.py", "pyproject.toml", "README.md", "compression/__init__.py",
                     "decompression/__init__.py"):
            if not (folders[t] / need).exists():
                sys.exit(f"missing {folders[t] / need}")
        if not (stages[t] / "compressed.pt").exists():
            sys.exit(f"missing {stages[t] / 'compressed.pt'}")
        print(f"[ok] {t}%: {folders[t].relative_to(REPO)}  +  {stages[t]}")
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=REPO, stdout=subprocess.PIPE,
                            universal_newlines=True).stdout.split()
    other = [s for s in staged if not s.startswith(f"{ROLL}/{LABEL}/")]
    if other:
        sys.exit(f"other files are already staged in git, unstage them first: {other[:5]}")

    # 2. git
    if not a.skip_git:
        print("[git] commit and push only the EndTerm folders")
        run(["git", "add", "--", f"{ROLL}/{LABEL}"], ex)
        run(["git", "commit", "-m", MESSAGE], ex)
        run(["git", "push", "origin", "main"], ex)

    # 3. Hugging Face
    if not a.skip_hf:
        print("[hf] create public repos and upload the staged checkpoints")
        if ex:
            from huggingface_hub import HfApi
            api = HfApi()
        for t in TIERS:
            repo_id = f"{HF_USER}/{ROLL}-{LABEL}-Compression{t}-Submission01"
            print(f"  {stages[t]}  ->  https://huggingface.co/{repo_id}")
            if ex:
                api.create_repo(repo_id, exist_ok=True, private=False)
                api.upload_folder(repo_id=repo_id, folder_path=str(stages[t]))

    # 4. eval CSV
    csv = EVAL / "endterm_submissions.csv"
    header = ("Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,HuggingFace URL,"
              "Are you submitting this model for Track 2? ,You must sign the honor code pledge for every submission.")
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rows = [f"{now},{EMAIL},{NAME},{ROLL},{t}%,https://github.com/{GH_USER}/CS6013/tree/main/{ROLL}/{LABEL}/"
            f"Compression_{t}/Submission01,https://huggingface.co/{HF_USER}/{ROLL}-{LABEL}-Compression{t}-Submission01,"
            f"No,{PLEDGE}" for t in TIERS]
    print(f"[csv] {csv}")
    if ex:
        csv.write_text(header + "\n" + "\n".join(rows) + "\n")
    print("\nThen, to run the course evaluator on the pushed submissions:\n"
          f"  cd {EVAL} && source environment.sh && bash eval_endterm.sh --week {LABEL} endterm_submissions.csv "
          "endterm_submissions.results.csv --interact")


if __name__ == "__main__":
    main()
