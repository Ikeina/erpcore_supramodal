#!/bin/bash
#SBATCH --job-name=erpcore_agg
#SBATCH --account=YOURPIRG
#SBATCH --partition=compute
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-5                   # one per grid cell
#SBATCH --output=logs/agg_%a.out
module purge
module load miniconda3
conda activate erpcore

CELL=$SLURM_ARRAY_TASK_ID
# DISCOVERY PHASE: pass the discovery subjects only. After the finalization
# commit, rerun with all subjects and compute confirmatory stats on the
# confirmation set (prereg item 16).
SUBJECTS=$(python - <<'PY'
from erpcore_supramodal.split import make_split
print(" ".join(make_split()["discovery"]))
PY
)
python code/run_03_ged_lopo.py --cell-index "$CELL" --subjects $SUBJECTS
python code/run_05_pica.py     --cell-index "$CELL" --subjects $SUBJECTS
python code/run_06_stats.py    --cell-index "$CELL" --set discovery
python code/run_07_reliability_filter.py --cell-index "$CELL" \
       --export-version 0.0.0-provisional
