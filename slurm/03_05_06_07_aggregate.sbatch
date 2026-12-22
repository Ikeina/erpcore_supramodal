#!/bin/bash
#SBATCH --job-name=erpcore_agg
#SBATCH --account=swannlab
#SBATCH --partition=compute
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-5
#SBATCH --output=logs/agg_%a.out
module purge
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT=/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files
CELL=$SLURM_ARRAY_TASK_ID
SUBJECTS=$(python -c 'import json; print(" ".join(json.load(open("config/split.json"))["discovery"]))')
python code/run_03_ged_lopo.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_05_pica.py     --cell-index "$CELL" --subjects $SUBJECTS
python code/run_06_stats.py    --cell-index "$CELL" --set discovery
python code/run_07_reliability_filter.py --cell-index "$CELL" --export-version 0.0.0-provisional
