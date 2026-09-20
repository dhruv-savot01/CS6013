#!/bin/bash
# Run this yourself (not by Claude) — it pushes public artifacts:
#   1. commits + pushes the two new submission folders to GitHub
#   2. creates the two HF repos and uploads their compressed checkpoints
#   3. builds the eval CSV row for both targets
#   4. runs the TAs' eval.sh against both, end to end
#
# Usage:  ! GITHUB_TOKEN=ghp_... SLACK_WEBHOOK_URL=... bash ~/CS6013/scripts/finish_submission.sh
set -euo pipefail

REPO="$HOME/CS6013"
EVALREPO="$HOME/CS6013Fall_ProjectEval"
ROLL="24B4238"
WEEK="05"
HF_USER="DhruvSavot01"
GH_USER="dhruv-savot01"

cd "$REPO"

echo "=== 1) git add + commit + push ==="
git add "${ROLL}/" .gitignore mixed_entropy_submission/pyproject.toml scripts/run_submission_compress.sbatch scripts/finish_submission.sh
git commit -m "Add Week05 Compression_40/Compression_20 submissions (compress.py/decompress.py CLI, multimodal-class fix)"
git push origin main

echo "=== 2) create HF repos + upload checkpoints ==="
source "$REPO/.venv/bin/activate"
python3 - <<'PYEOF'
from huggingface_hub import HfApi
api = HfApi()
jobs = [
    ("DhruvSavot01/24B4238-Week05-Compression40-Submission01",
     "/home/rethinkingai-self/24b4238/cs6013_work/submissions/compression_40"),
    ("DhruvSavot01/24B4238-Week05-Compression20-Submission01",
     "/home/rethinkingai-self/24b4238/cs6013_work/submissions/compression_20"),
]
for repo_id, local_dir in jobs:
    api.create_repo(repo_id, exist_ok=True, private=False)
    print(f"pushing {local_dir} -> {repo_id} ...")
    api.upload_folder(repo_id=repo_id, folder_path=local_dir)
    print("done:", repo_id)
PYEOF

echo "=== 3) build eval CSV rows ==="
cd "$EVALREPO"
cat > week05_submissions.csv <<CSV
Timestamp,Email Address,Name,Roll no.,Compression Target,GitHub URL,HuggingFace URL,Are you submitting this model for Track 2? ,You must sign the honor code pledge for every submission.
$(date -Is),dhruvsavot01@gmail.com,Dhruv Savot,${ROLL},40%,https://github.com/${GH_USER}/CS6013/tree/main/${ROLL}/Week${WEEK}/Compression_40/Submission01,https://huggingface.co/${HF_USER}/${ROLL}-Week${WEEK}-Compression40-Submission01,No,"""I hereby declare that this submission is my own work and I have not shared my code or artifacts with any other student. I understand that any violation of the honor code will result in a grade of 0 for the project."""
$(date -Is),dhruvsavot01@gmail.com,Dhruv Savot,${ROLL},20%,https://github.com/${GH_USER}/CS6013/tree/main/${ROLL}/Week${WEEK}/Compression_20/Submission01,https://huggingface.co/${HF_USER}/${ROLL}-Week${WEEK}-Compression20-Submission01,No,"""I hereby declare that this submission is my own work and I have not shared my code or artifacts with any other student. I understand that any violation of the honor code will result in a grade of 0 for the project."""
CSV

echo "=== 4) run eval.sh (needs GITHUB_USERNAME + GITHUB_TOKEN in env) ==="
: "${GITHUB_TOKEN:?export GITHUB_TOKEN=ghp_... before running this script}"
GITHUB_USERNAME="${GITHUB_USERNAME:-$GH_USER}"
export GITHUB_USERNAME GITHUB_TOKEN
bash eval.sh --week "${WEEK}" week05_submissions.csv week05.results.csv --interact

echo "=== done — see week05.results.csv ==="
cat week05.results.csv
