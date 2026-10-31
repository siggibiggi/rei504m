#!/bin/bash
# JURECA job for US22 (Sprint 4): faster trunk mask model for the phone (breast-height strip + light architecture).
# 1. Measures CPU speed and model size (4 threads, like a phone) for full vs strip and resnet18 vs light.
# 2. Trains and evaluates the fast phone model (--arch light --strip 96 by default) on the packed Orb dataset.
#
# Submit from the repo folder on a JURECA login node:
#   export GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8
#   PACK=orb_oct26_640 sbatch scripts/jureca_phone_seg.sbatch --epochs 10
#   for s in 0 1 2; do SEED=$s PACK=orb_oct26_640 sbatch scripts/jureca_phone_seg.sbatch --epochs 10; done
#
# To evaluate an already-trained full-photo run on a breast-height strip only (no training):
#   PACK=orb_oct26_640 sbatch scripts/jureca_train_seg.sbatch --eval-only "$GROUP_DIR/runs/<run>" --strip 96
#SBATCH --job-name=rei504m_phone
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${PACK:?set PACK to the packed folder in \$GROUP_DIR/processed, for example orb_oct26_640}"

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1

export TORCH_HOME=$GROUP_DIR/torch_cache
umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

STRIP="${STRIP:-96}"
ARCH="${ARCH:-light}"

mkdir -p "$GROUP_DIR/runs" ~/rei504m_results
python scripts/model_size_speed.py --threads 4 --strip "$STRIP" \
    --out "$GROUP_DIR/runs/model_size_speed_strip${STRIP}.json"
cp "$GROUP_DIR/runs/model_size_speed_strip${STRIP}.json" ~/rei504m_results/

srun python scripts/train_seg.py \
    --pack "$GROUP_DIR/processed/$PACK" \
    --runs "$GROUP_DIR/runs" \
    --arch "$ARCH" \
    --strip "$STRIP" \
    --seed "${SEED:-0}" --workers 16 "$@"
