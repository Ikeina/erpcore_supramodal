#!/bin/bash
#SBATCH --job-name=erpcore_surr
#SBATCH --account=YOURPIRG
#SBATCH --partition=compute
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=0-4799%400            # 40 subj x 6 cells x 20 chunks of 50 reps
#SBATCH --output=logs/surr_%a.out
module purge
module load miniconda3
conda activate erpcore

N_SUB=40; N_CELL=6; CHUNK=50; N_CHUNK=20
i=$SLURM_ARRAY_TASK_ID
CELL=$(( i / (N_SUB * N_CHUNK) ))
rem=$(( i % (N_SUB * N_CHUNK) ))
SUBIDX=$(( rem / N_CHUNK ))
CH=$(( rem % N_CHUNK ))
SUB=$(printf "%03d" $(( SUBIDX + 1 )))
START=$(( CH * CHUNK ))
python code/run_04_surrogates.py --subject "$SUB" --cell-index "$CELL" \
       --start "$START" --n "$CHUNK"
