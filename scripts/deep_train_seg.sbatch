#!/bin/bash
# Trains the trunk mask model and measures the DBH it gives on the test trees (Sprint 3). Submit from the
# repo folder after scripts/deep_pack_orb.sbatch, with GROUP_DIR set to our group folder:
#   export GROUP_DIR=...
#   sbatch scripts/deep_train_seg.sbatch
# Repeated runs with other seeds, to see how much the result varies (US12):
#   for s in 1 2; do SEED=$s sbatch scripts/deep_train_seg.sbatch; done
# Results in $GROUP_DIR/runs/seg_<job>_seed<seed>; the small files are also copied to ~/rei504m_results.
#SBATCH --job-name=rei504m_seg
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

# the pretrained ResNet18 weights are read from the group folder
export TORCH_HOME=$GROUP_DIR/torch_cache

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/train_seg.py \
    --pack "$GROUP_DIR/processed/${PACK:-orb_oct21_640}" \
    --runs "$GROUP_DIR/runs" \
    --seed "${SEED:-0}" --workers 12 "$@"
