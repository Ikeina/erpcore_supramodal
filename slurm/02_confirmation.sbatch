#!/bin/bash
#SBATCH --job-name=erpcore_02c
#SBATCH --account=swannlab
#SBATCH --partition=compute,computelong
#SBATCH --array=0-119
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/subj_conf_%a.out
#SBATCH --error=logs/subj_conf_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT="${ERPCORE_BIDS_ROOT:-/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files}"
SUBJECTS=($(python -c 'import json; print(" ".join(json.load(open("config/split.json"))["confirmation"]))'))
SUB=${SUBJECTS[$((SLURM_ARRAY_TASK_ID / 6))]}
CELL=$((SLURM_ARRAY_TASK_ID % 6))
python code/run_02_subject_level.py --subject "$SUB" --cell-index "$CELL"
