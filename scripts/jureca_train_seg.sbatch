#!/bin/bash
#SBATCH --job-name=rei504m_seg
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8/runs/slurm-%x-%j.out

GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8
RUN_DIR=$GROUP_DIR/runs/seg_${SLURM_JOB_ID}_seed${SEED:-0}

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1
export TORCH_HOME=$GROUP_DIR/torch_cache
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
umask 007

srun python scripts/train_seg.py \
    --pack "$GROUP_DIR/processed/${PACK:-orb_5nov_640}" \
    --runs "$GROUP_DIR/runs" \
    --seed "${SEED:-0}" --workers 12 "$@"

JOB_HOURS=$(awk "BEGIN { print $SECONDS / 3600 }")
python scripts/training_cost.py --summary "$RUN_DIR/summary.json" --hours "$JOB_HOURS" \
    --out "$RUN_DIR/training_cost.md"
