# One PV-style round for the 10% tier (run via scripts/tenpct/run_steps.sbatch with all GPUs of a node).
#   env: PV (run name), START (restored HF dir to train from), LR, FTSTEPS
# 1. continuous step: full-weight KL distillation on all GPUs (scripts/pv/ft_full.py)
# 2. discrete step: GPTQ/LDLQ trellis re-quantization with the staged 10% package (P75 settings), KL before recovery
# 3. recovery (100 min and 400 min in parallel), pack, restore, KL; AIME + HMMT for both
set -x
NG=$(nvidia-smi -L | wc -l)
D=24B4238/_next/Compression_10/Submission01
FT=$W/pv/${PV}_ft
mkdir -p $W/pv
if [ ! -f $FT/model.safetensors ]; then
  PYTHONPATH=$FLA_PATH $PY -m torch.distributed.run --standalone --nproc_per_node $NG scripts/pv/ft_full.py \
    --student $START --out $FT --lr $LR --steps $FTSTEPS
fi
$PY scripts/tenpct/kl_eval.py --student $FT --out $W/pv/kl.jsonl
Q=$W/nl/t10_${PV}
if [ ! -f $Q/compressed.pt ]; then
  mkdir -p $Q
  (unset CS6013_CALIB_FILE; cd $D && PYTHONPATH=$FLA_PATH $PY -c "from compression.quantize import quantize_checkpoint; quantize_checkpoint('Qwen-3.5-4B', '$FT', '$Q')")
fi
$PY scripts/nl_size.py $Q/compressed.pt | tee $Q/size.txt
(cd $D && $PY decompress.py --model_name Qwen-3.5-4B --checkpoint_path $Q --output_path ${Q}_hf)
$PY scripts/tenpct/kl_eval.py --student ${Q}_hf --out $W/pv/kl.jsonl
G=(${CUDA_VISIBLE_DEVICES//,/ })
recover() {  # $1 run name, $2 minutes, $3 gpu
  R=$1
  CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$FLA_PATH $PY scripts/tenpct/recover.py --student ${Q}_hf --compressed $Q/compressed.pt \
    --traces $W/distill/traces.pt --out $W/tenpct/runs/$R --max-steps 3000 --minutes $2 --rank 16 --alpha 32 --lr 1.5e-4 --seed 1
  $PY scripts/tenpct/pack_adapter.py --src $Q --state $W/tenpct/runs/$R/state.pt --out $W/nl/t10_$R
  $PY scripts/nl_size.py $W/nl/t10_$R/compressed.pt | tee $W/nl/t10_$R/size.txt
  (cd $D && $PY decompress.py --model_name Qwen-3.5-4B --checkpoint_path $W/nl/t10_$R --output_path $W/nl/t10_${R}_hf)
  CUDA_VISIBLE_DEVICES=$3 $PY scripts/tenpct/kl_eval.py --student $W/nl/t10_${R}_hf --out $W/pv/kl.jsonl
  export PATH=/opt/slurm/bin:$PATH
  for d in aime hmmt; do for part in dgx l40 a40; do
    sbatch --parsable --partition=$part --qos=$part --gres=gpu:1 --cpus-per-task=6 --mem=64G --time=12:00:00 \
      --job-name=cs6013-eval --export=ALL,TAG=g_t10_$R,MODEL=$W/nl/t10_${R}_hf,DATASET=$d,EXTRA_ARGS="--protocol grader" \
      scripts/run_math500_vllm.sbatch && break
  done; done
  echo "=== PV_RECOVER_OK $R ==="
}
( recover ${PV}_R 100 ${G[0]} ) > logs/rec-${PV}_R.out 2>&1 &
( recover ${PV}_R400 400 ${G[1]} ) > logs/rec-${PV}_R400.out 2>&1 &
wait
echo "=== PV_ROUND_OK $PV ==="
