#!/bin/bash
# JURECA version of deep_train_seg.sbatch: trains the trunk mask model on one A100 and measures the DBH it
# gives on the test trees (Sprint 3). Submit from the repo folder on a JURECA login node, after
# scripts/jureca_pack_orb.sbatch, with GROUP_DIR set to our group folder on JURECA:
#   export GROUP_DIR=/p/scratch/training2654/rei504m_group3/<our folder>
#   PACK=<name>_640 sbatch scripts/jureca_train_seg.sbatch --epochs 10
#   for s in 1 2; do SEED=$s PACK=<name>_640 sbatch scripts/jureca_train_seg.sbatch --epochs 10; done
# JURECA's GPU nodes have no internet: the ResNet18 weights must be in $GROUP_DIR/torch_cache first
# (download them once on a login node, see docs/JSC_GUIDE.md).
# Results in $GROUP_DIR/runs/seg_<job>_seed<seed>; the small files are also copied to ~/rei504m_results.
#SBATCH --job-name=rei504m_seg
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${PACK:?set PACK to the packed folder in \$GROUP_DIR/processed, for example orb_oct27_640}"

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1

# the pretrained ResNet18 weights are read from the group folder (no internet on the GPU nodes)
export TORCH_HOME=$GROUP_DIR/torch_cache

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/train_seg.py \
    --pack "$GROUP_DIR/processed/$PACK" \
    --runs "$GROUP_DIR/runs" \
    --seed "${SEED:-0}" --workers 16 "$@"
