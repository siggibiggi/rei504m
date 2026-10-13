#!/bin/bash
# Smoke test job for JURECA (US8). Submit from the repo folder:
#   sbatch scripts/jureca_smoke.sbatch
#SBATCH --job-name=rei504m_smoke
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
# job output goes to the group runs folder, so the whole group can read it
#SBATCH --output=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8/runs/slurm-%x-%j.out

# our private group folder on JURECA scratch (DATA_CONTRACT.md, section 6)
GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1

umask 007
nvidia-smi
srun python scripts/train_smoke.py --steps 50 --batch-size 2 --runs "$GROUP_DIR/runs"
