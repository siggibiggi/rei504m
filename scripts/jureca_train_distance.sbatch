#!/bin/bash
# Distance model (Sprint 4): trains on one or more packed Orb datasets on one A100, then measures their synthetic
# test trees and, if REAL is set, Orb's real trees. Submit from the repo folder on a JURECA login node:
#   export GROUP_DIR=/p/scratch/training2654/rei504m_group3/<our folder>
#   PACKS="orb_oct26_640 orb_5nov_640" REAL=~/haukadalur sbatch scripts/jureca_train_distance.sbatch
# Uses OpenCV, so Stages/2025 (no Pillow there; the scripts work without it). Starts from the encoder of the
# trunk mask model in SEG_RUN. Results in $GROUP_DIR/runs/dist_<job>_seed0.
#SBATCH --job-name=rei504m_dist
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${PACKS:?set PACKS to one or more packed folders in \$GROUP_DIR/processed}"
SEG_RUN=${SEG_RUN:-seg_15751364_seed0}

module load Stages/2025 GCCcore/.13.3.0 OpenCV/4.11.0-contrib PyTorch torchvision

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
PACK_PATHS=$(for p in $PACKS; do printf '%s ' "$GROUP_DIR/processed/$p"; done)
srun python3 scripts/train_distance.py \
    --pack $PACK_PATHS \
    --runs "$GROUP_DIR/runs" \
    --seg-run "$GROUP_DIR/runs/$SEG_RUN" \
    ${REAL:+--real "$REAL"} --workers 16 "$@"
