#!/bin/bash
#SBATCH --job-name=rei504m_bench
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/p/scratch/joaiml/rei504m_group3/data_bcc7993822f8/runs/bench-%x-%j.out

GROUP_DIR=/p/scratch/joaiml/rei504m_group3/data_bcc7993822f8
module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2
export TORCH_HOME=$GROUP_DIR/torch_cache
umask 007
srun python scripts/benchmark_gpu.py \
    --model seg \
    --batch-sizes 8 16 \
    --out "$GROUP_DIR/runs/benchmark_deep_${SLURM_JOB_ID}.json" "$@"
