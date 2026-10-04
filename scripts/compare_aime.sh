#!/bin/bash
# Paired comparison of all AIME 2024+2025 arms vs bf16 (control first).
cd "$HOME/CS6013"
R=evaluation/results/vllm
"$HOME/CS6013/.venv/bin/python" scripts/compare_vllm_arms.py $R/aime2425_bf16_t1x4.json \
  $R/aime2425_c40_t1x4.json $R/aime2425_e20_r3_r8_t1x4.json $R/aime2425_e20_s1_r8_step60_t1x4.json \
  $R/aime2425_t10_T1_R2_t1x4.json
