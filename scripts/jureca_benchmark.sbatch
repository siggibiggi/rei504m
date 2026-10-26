#!/bin/bash
#SBATCH --job-name=rei504m_bench
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --output=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8/runs/bench-%x-%j.out

GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8
module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1
export TORCH_HOME=$GROUP_DIR/torch_cache
umask 007
srun python scripts/benchmark_gpu.py \
    --model seg \
    --batch-sizes 8 16 32 \
    --gpus 1 2 4 \
    --out "$GROUP_DIR/runs/benchmark_jureca_scaling_${SLURM_JOB_ID}.json" "$@"
