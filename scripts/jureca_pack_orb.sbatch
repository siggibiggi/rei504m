#!/bin/bash
# JURECA version of deep_pack_orb.sbatch (DEEP's Stages/2024 software stopped working on 27 October 2026; Orb's
# datasets are on JURECA too). Packs a .tar into images.npy and masks.npy for fast training (US5).
# Submit from the repo folder on a JURECA login node, with GROUP_DIR set to our group folder on JURECA:
#   export GROUP_DIR=/p/scratch/training2654/rei504m_group3/<our folder>
#   TAR=/p/project1/training2654/orb/<file>.tar PACK=<name>_640 sbatch scripts/jureca_pack_orb.sbatch
# Only CPU work (32 cores decode the photos); the partition gives a GPU with the job, which is not used here.
#SBATCH --job-name=rei504m_pack
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${TAR:?set TAR to the .tar file from Orb}"
: "${PACK:?set PACK to the name of the packed folder, for example orb_oct27_640}"

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/pack_orb.py --tar "$TAR" --out "$GROUP_DIR/processed/$PACK" --workers 32 "$@"
