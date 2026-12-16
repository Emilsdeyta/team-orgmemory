#!/bin/bash
# M1 and M2 jobs on the Academy GPU (#14, #15). Submit from the repo root; one job of the team runs at a time,
# so tell the others first.
#   sbatch scripts/retrieval.sbatch prepare          # zero-shot index, B1/B2 on dev, hybrid negatives for M2
#   sbatch --gres=gpu:1g.20gb:1 --time=00:30:00 scripts/retrieval.sbatch smoke   # debug slice, overfit checks
#   sbatch scripts/retrieval.sbatch sweep-m1         # 3 batch/epoch settings, seed 42; choose on dev
#   sbatch scripts/retrieval.sbatch m1 42            # then 13 and 2026
#   sbatch scripts/retrieval.sbatch m2 m2_time 42    # m2_text and m2_time, three seeds each
# Training writes checkpoints/<model>/raw_seed<seed>; its average with the zero-shot model, the one the
# configs use, is checkpoints/<model>/seed<seed> (orgmemory.retrieval.average).
# A job resubmitted with the same arguments resumes from its last checkpoint.
# DEV_QUESTIONS is the dev set to choose on; it is questions/dev.jsonl once the questions are frozen (#10).
#SBATCH --job-name=retrieval
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=retrieval-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source "${RETRIEVAL_VENV:-/data/teams/team15/envs/retrieval}/bin/activate"
export HF_HOME="${HF_HOME:-/data/teams/team15/hf_cache}"
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false
DEV_QUESTIONS="${DEV_QUESTIONS:-questions/dev.jsonl}"

dev() {  # dev <retriever> <encoder> <result name> [more eval_dev options]
  python -m orgmemory.retrieval.eval_dev --questions "$DEV_QUESTIONS" --retriever "$1" --dense "$2" --name "$3" "${@:4}"
}

mode="${1:-smoke}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

case "$mode" in
  smoke)    # ~200 pairs / 25 questions per model: the loss must go to ~0 and train accuracy to ~100
    if [ ! -f data/interim/hybrid_negatives.jsonl ]; then
      echo "run 'prepare' first: M2 needs data/interim/hybrid_negatives.jsonl" >&2
      exit 2
    fi
    python -m orgmemory.retrieval.train_m1 --limit 200 --batch 64 --epochs 10 --tag smoke
    for v in m2_text m2_time; do
      python -m orgmemory.retrieval.train_m2 --variant "$v" --limit 25 --epochs 20 --batch 32 --tag smoke
    done
    ;;
  prepare)
    dev dense BAAI/bge-base-en-v1.5 b1_dense_zs
    dev hybrid BAAI/bge-base-en-v1.5 b2_hybrid_zs
    python -m orgmemory.retrieval.negatives --retriever hybrid --guarded data/interim/guarded_doc_ids.txt \
      --out data/interim/hybrid_negatives.jsonl
    ;;
  sweep-m1)
    for setting in "512 2" "128 2" "128 1"; do
      read -r batch epochs <<< "$setting"
      tag="b${batch}e${epochs}"
      python -m orgmemory.retrieval.train_m1 --seed 42 --batch "$batch" --epochs "$epochs" --tag "$tag" --resume
      dev dense "checkpoints/m1/${tag}_seed42" "m1_${tag}_s42"
    done
    ;;
  m1)
    seed="${2:?seed}"
    python -m orgmemory.retrieval.train_m1 --seed "$seed" --tag raw --resume
    python -m orgmemory.retrieval.average m1 "checkpoints/m1/raw_seed$seed" "checkpoints/m1/seed$seed"
    dev dense "checkpoints/m1/raw_seed$seed" "m1_raw_dense_s$seed"
    dev dense "checkpoints/m1/seed$seed" "m1_dense_s$seed"
    dev hybrid "checkpoints/m1/seed$seed" "m1_hybrid_s$seed"
    ;;
  m2)
    variant="${2:?variant}" seed="${3:?seed}"
    python -m orgmemory.retrieval.train_m2 --variant "$variant" --seed "$seed" --tag raw --resume
    python -m orgmemory.retrieval.average m2 "checkpoints/$variant/raw_seed$seed" "checkpoints/$variant/seed$seed"
    for kind in raw_ ""; do
      dev hybrid BAAI/bge-base-en-v1.5 "${variant}_${kind}s$seed" \
        --m2 "$variant" --m2-model "checkpoints/$variant/${kind}seed$seed"
    done
    ;;
  *)
    echo "unknown mode $mode (smoke | prepare | sweep-m1 | m1 <seed> | m2 <variant> <seed>)" >&2
    exit 2
    ;;
esac
