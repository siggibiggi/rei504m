#!/bin/bash
#SBATCH --job-name=rei504m_bench
#SBATCH --account=training2654
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:45:00
#SBATCH --output=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8/runs/bench-%x-%j.out

GROUP_DIR=/p/scratch/training2654/rei504m_group3/data_bcc7993822f8
OUT_DIR=$GROUP_DIR/runs/benchmark_ddp_${SLURM_JOB_ID}
PACK=${PACK-orb_5nov_640}

module load Stages/2026 GCCcore/.14.3.0 PyTorch/2.9.1 torchvision/0.24.1
export TORCH_HOME=$GROUP_DIR/torch_cache
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
umask 007
mkdir -p "$OUT_DIR"

for GPUS in 1 2 4; do
    DATA_ARGS=()
    if [ -n "$PACK" ]; then
        DATA_ARGS=(--pack "$GROUP_DIR/processed/$PACK" --workers $(( SLURM_CPUS_PER_TASK / GPUS - 1 )))
    fi
    srun torchrun --standalone --nproc_per_node="$GPUS" scripts/benchmark_gpu.py \
        --batch-sizes 32 64 128 \
        "${DATA_ARGS[@]}" \
        --out "$OUT_DIR/gpus_${GPUS}.json" "$@"
done

python scripts/benchmark_table.py "$OUT_DIR"/gpus_*.json --out "$OUT_DIR/scaling_table.md"
