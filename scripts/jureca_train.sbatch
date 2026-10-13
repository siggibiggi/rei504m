#!/bin/bash
# Training job for JURECA (US8 + US9). Submit from the repo folder:
#   sbatch scripts/jureca_train.sbatch
# Another data file and extra train.py settings, for example run 2:
#   NPZ=sample_v2.npz sbatch scripts/jureca_train.sbatch --radius-weight 5
# Needs the npz and processed/split_v1.json in the group folder.
#SBATCH --job-name=rei504m_train
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
# job output goes to the group runs folder, so the whole group can read it
#SBATCH --output=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8/runs/slurm-%x-%j.out

# our private group folder on JURECA scratch (DATA_CONTRACT.md, section 6)
GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1

# GPU nodes have no internet, so the pretrained ResNet weights are read from the group folder
export TORCH_HOME=$GROUP_DIR/torch_cache

umask 007
srun python scripts/train.py \
    --data-root "$GROUP_DIR/raw" \
    --npz "$GROUP_DIR/processed/${NPZ:-sample_v1.npz}" \
    --split "$GROUP_DIR/processed/split_v1.json" \
    --runs "$GROUP_DIR/runs" \
    --model resnet --epochs 30 --batch-size 8 --workers 8 "$@"
