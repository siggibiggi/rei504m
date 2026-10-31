#!/bin/bash
# Packs Orb's .tar dataset into images.npy and masks.npy for fast training (US5). Submit from the repo folder,
# with GROUP_DIR set to our group folder (the path in deep_train.sbatch):
#   export GROUP_DIR=...
#   sbatch scripts/deep_pack_orb.sbatch
# When Orb adds a new .tar, pack it into its own folder:
#   TAR=/p/project1/training2654/orb/dataset_<date>.tar PACK=orb_<date>_640 sbatch scripts/deep_pack_orb.sbatch
# Only CPU work; the partition gives a GPU with the job, which is not used here.
#SBATCH --job-name=rei504m_pack
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/pack_orb.py \
    --tar "${TAR:-/p/project1/training2654/orb/dataset_oct21.tar}" \
    --out "$GROUP_DIR/processed/${PACK:-orb_oct21_640}" \
    --workers 16 "$@"
