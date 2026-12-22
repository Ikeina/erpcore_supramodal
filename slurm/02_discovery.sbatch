#!/bin/bash
#SBATCH --job-name=erpcore_subj_disc
#SBATCH --account=swannlab
#SBATCH --partition=compute
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-119
#SBATCH --output=logs/subj_disc_%a.out
module purge
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT=/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files
SUBJECTS=($(python -c "import json; print(' '.join(json.load(open('config/split.json'))['discovery']))"))
CELL=$(( SLURM_ARRAY_TASK_ID / 20 ))
SUB=${SUBJECTS[$(( SLURM_ARRAY_TASK_ID % 20 ))]}
python code/run_02_subject_level.py --subject "$SUB" --cell-index "$CELL"
