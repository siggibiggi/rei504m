#!/bin/bash
# Hints for the second mask model (scripts/make_hints.py): the first model's masks of all 7 photos and the
# cameras give a 3D trunk, drawn back into every photo. Submit from the repo folder, with GROUP_DIR set:
#   export GROUP_DIR=...
#   RUN=seg_911486_seed0 sbatch scripts/deep_make_hints.sbatch
# Writes $GROUP_DIR/processed/<pack>/hints_<RUN>.npy and .json.
#SBATCH --job-name=rei504m_hints
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${RUN:?set RUN to the run folder name of the first mask model, for example seg_911486_seed0}"

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

umask 007
srun python scripts/make_hints.py \
    --pack "$GROUP_DIR/processed/${PACK:-orb_oct21_640}" \
    --run "$GROUP_DIR/runs/$RUN" "$@"
