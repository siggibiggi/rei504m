#!/bin/bash
# Accuracy by species and tree size for a finished run (US12). Nothing is trained.
# Submit from the repo folder, with GROUP_DIR set to our group folder (the path in deep_train.sbatch):
#   export GROUP_DIR=...
#   RUN=train_resnet_910922 NPZ=orb5k_v2.npz SPLIT=orb5k_split.json \
#       DATA_ROOT=/p/scratch/joaiml/orb/datasets/5k_unique sbatch scripts/deep_evaluate.sbatch
# The CSV and JSON files are written next to best.pt in $GROUP_DIR/runs/$RUN,
# the job log (slurm-rei504m_eval-<job>.out) in the folder you submit from.
#SBATCH --job-name=rei504m_eval
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${RUN:?set RUN to the run folder, for example train_resnet_910922}"

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

umask 007
# give srun all the CPU cores asked for above, so the 8 photo loaders run in parallel
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/evaluate.py \
    --run "$GROUP_DIR/runs/$RUN" \
    --data-root "${DATA_ROOT:-$GROUP_DIR/raw}" \
    --npz "$GROUP_DIR/processed/${NPZ:-sample_v1.npz}" \
    --split "$GROUP_DIR/processed/${SPLIT:-split_v1.json}" \
    --batch-size 16 --workers 8 "$@"
