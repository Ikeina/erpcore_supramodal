#!/bin/bash
#SBATCH --job-name=erpcore_agg
#SBATCH --account=swannlab
#SBATCH --partition=compute,computelong
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/agg_%a.out
#SBATCH --error=logs/agg_%a.err

# Aggregate per cell, v0.1.2: GED/LOPO -> P-ICA -> stats -> H1b pattern
# addendum test -> reliability + provisional filter export.
# Submit AFTER the surrogate rerun finishes (or with --dependency=afterok).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT="${ERPCORE_BIDS_ROOT:-/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files}"

SUBJECTS=$(python -c 'import json; print(" ".join(json.load(open("config/split.json"))["discovery"]))')
CELL=${SLURM_ARRAY_TASK_ID}

python code/run_03_ged_lopo.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_05_pica.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_06_stats.py --cell-index "$CELL" --set discovery
python code/run_09_h1b_pattern.py --cell-index "$CELL" --set discovery
python code/run_07_reliability_filter.py --cell-index "$CELL" --export-version 0.0.0-provisional
echo "cell $CELL done"
