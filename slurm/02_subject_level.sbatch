#!/bin/bash
#SBATCH --job-name=erpcore_subj
#SBATCH --account=YOURPIRG            # your Talapas PIRG
#SBATCH --partition=compute
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-239                 # 40 subjects x 6 cells
#SBATCH --output=logs/subj_%a.out
# Talapas (racs.uoregon.edu): module system; conda env built from environment.yml
module purge
module load miniconda3
conda activate erpcore

SUBJECTS=($(python - <<'PY'
print(" ".join(f"{i:03d}" for i in range(1, 41)))
PY
))
CELL=$(( SLURM_ARRAY_TASK_ID / 40 ))
SUB=${SUBJECTS[$(( SLURM_ARRAY_TASK_ID % 40 ))]}
python code/run_02_subject_level.py --subject "$SUB" --cell-index "$CELL"
