#!/bin/bash
# M3 jobs on the Academy GPU (#18). Submit from the repo root:
#   sbatch --gres=gpu:1g.20gb:1 --time=00:30:00 scripts/m3.sbatch smoke   # debug slice
#   sbatch scripts/m3.sbatch zeroshot
#   sbatch scripts/m3.sbatch train 42          # then 13 and 2026
# Uses its own venv (M3_VENV) so the team venv stays as it is. The job resumes from its last
# checkpoint when resubmitted with the same arguments.
#SBATCH --job-name=m3
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=m3-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source "${M3_VENV:-/data/teams/team15/envs/m3}/bin/activate"
export HF_HOME="${HF_HOME:-/data/teams/team15/hf_cache}"
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false

mode="${1:-smoke}"
seed="${2:-42}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

case "$mode" in
  smoke)    # 200 examples, overfit check, then the format on 50 val examples
    python -m orgmemory.summarize.train_lora --limit 200 --max-steps 30 --out runs/m3_smoke --resume
    python -m orgmemory.summarize.eval_m3 --adapter runs/m3_smoke/adapter --limit 50 --out runs/m3_smoke/l5_val
    ;;
  zeroshot) # the reference rows: same prompt, no adapter
    python -m orgmemory.summarize.eval_m3 --out runs/zs_1p5b/l5_val
    ;;
  train)
    python -m orgmemory.summarize.train_lora --seed "$seed" --out "runs/m3_seed$seed" --resume
    python -m orgmemory.summarize.eval_m3 --adapter "runs/m3_seed$seed/adapter" --out "runs/m3_seed$seed/l5_val"
    ;;
  merge)    # merged weights of the chosen seed for the GGUF export (#22)
    python -m orgmemory.summarize.train_lora --merge-from "runs/m3_seed$seed/adapter" --out "runs/m3_seed$seed"
    ;;
  *)
    echo "unknown mode $mode (smoke | zeroshot | train <seed> | merge <seed>)" >&2
    exit 2
    ;;
esac
