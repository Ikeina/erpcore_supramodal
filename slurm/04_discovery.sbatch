#!/bin/bash
#SBATCH --job-name=erpcore_surr_disc
#SBATCH --account=swannlab
#SBATCH --partition=compute
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=0-2399%300
#SBATCH --output=logs/surr_disc_%a.out
module purge
module load miniconda3/20240410
conda activate erpcore
export ERPCORE_BIDS_ROOT=/projects/swannlab/sparmi/erpcore/ERP_CORE_BIDS_Raw_Files
SUBJECTS=($(python -c "import json; print(' '.join(json.load(open('config/split.json'))['discovery']))"))
N_SUB=20; CHUNK=50; N_CHUNK=20
i=$SLURM_ARRAY_TASK_ID
CELL=$(( i / (N_SUB * N_CHUNK) ))
rem=$(( i % (N_SUB * N_CHUNK) ))
SUB=${SUBJECTS[$(( rem / N_CHUNK ))]}
START=$(( (rem % N_CHUNK) * CHUNK ))
python code/run_04_surrogates.py --subject "$SUB" --cell-index "$CELL" --start "$START" --n "$CHUNK"
