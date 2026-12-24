#!/bin/bash
#SBATCH --job-name=erpcore_aggc
#SBATCH --account=swannlab
#SBATCH --partition=compute,computelong
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/aggc_%a.out
#SBATCH --error=logs/aggc_%a.err
# Confirmation aggregate: run_03 over ALL 40 subjects (discovery rows are
# regenerated identically; confirmation rows are new), then confirmatory
# stats on the confirmation set, full-N robustness, pattern test on both,
# and the v1.0.0 group-filter release build (full N).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT="${ERPCORE_BIDS_ROOT:-/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files}"
SUBJECTS=$(python -c 'import json; s=json.load(open("config/split.json")); print(" ".join(sorted(s["discovery"]+s["confirmation"])))')
CELL=${SLURM_ARRAY_TASK_ID}
python code/run_03_ged_lopo.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_05_pica.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_06_stats.py --cell-index "$CELL" --set confirmation
python code/run_06_stats.py --cell-index "$CELL" --set all
python code/run_09_h1b_pattern.py --cell-index "$CELL" --set confirmation
python code/run_09_h1b_pattern.py --cell-index "$CELL" --set all
python code/run_07_reliability_filter.py --cell-index "$CELL" --export-version 1.0.0
echo "cell $CELL done"
