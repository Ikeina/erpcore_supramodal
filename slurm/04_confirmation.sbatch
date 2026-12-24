#!/bin/bash
#SBATCH --job-name=erpcore_04c
#SBATCH --account=swannlab
#SBATCH --partition=compute,computelong
#SBATCH --array=0-2399%300
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/surr_conf_%a.out
#SBATCH --error=logs/surr_conf_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT="${ERPCORE_BIDS_ROOT:-/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files}"
SUBJECTS=($(python -c 'import json; print(" ".join(json.load(open("config/split.json"))["confirmation"]))'))
ID=$SLURM_ARRAY_TASK_ID
SUB=${SUBJECTS[$((ID / 120))]}
CELL=$(((ID / 20) % 6))
CHUNK=$((ID % 20))
python code/run_04_surrogates.py --subject "$SUB" --cell-index "$CELL" \
  --start $((CHUNK * 50)) --n 50
