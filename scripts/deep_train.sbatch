#!/bin/bash
# Training job for DEEP (US8 + US9). Submit from the repo folder:
#   sbatch scripts/deep_train.sbatch
# Another data file, image folder or extra train.py settings, for example run 2:
#   NPZ=sample_v2.npz sbatch scripts/deep_train.sbatch --radius-weight 5
# Orb's big dataset is read in place, it is not copied:
#   DATA_ROOT=/p/scratch/joaiml/orb/datasets/5k_unique NPZ=... SPLIT=... sbatch scripts/deep_train.sbatch
#SBATCH --job-name=rei504m_train
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
# job output goes to the group runs folder, so the whole group can read it
#SBATCH --output=/p/scratch/joaiml/rei504m_group3/data_bcc7993822f8/runs/slurm-%x-%j.out

# our group folder on DEEP scratch (DATA_CONTRACT.md, section 6)
GROUP_DIR=/p/scratch/joaiml/rei504m_group3/data_bcc7993822f8

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

# pretrained ResNet weights are kept in the group folder, so they are downloaded only once
export TORCH_HOME=$GROUP_DIR/torch_cache

umask 007
srun python scripts/train.py \
    --data-root "${DATA_ROOT:-$GROUP_DIR/raw}" \
    --npz "$GROUP_DIR/processed/${NPZ:-sample_v1.npz}" \
    --split "$GROUP_DIR/processed/${SPLIT:-split_v1.json}" \
    --runs "$GROUP_DIR/runs" \
    --model resnet --epochs 30 --batch-size 8 --workers 8 "$@"
