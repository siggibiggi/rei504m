#!/bin/bash
# The two-step method on the old dataset's 531 test trees (5k_unique): a fair comparison with the
# Sprint 2 model (3.69 cm, run 910922). Nothing is trained. Submit from the repo folder:
#   export GROUP_DIR=...
#   RUN=seg_911486_seed0 sbatch scripts/deep_eval_old.sbatch
# Results next to the run's best.pt: predictions_old_test.csv and summary_old_test.json.
#SBATCH --job-name=rei504m_old
#SBATCH --account=joaiml
#SBATCH --partition=ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out

: "${GROUP_DIR:?set GROUP_DIR to the group folder first}"
: "${RUN:?set RUN to the trained run folder, for example seg_911486_seed0}"

module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

umask 007
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun python scripts/eval_old_dataset.py \
    --run "$GROUP_DIR/runs/$RUN" \
    --data-root "${DATA_ROOT:-/p/scratch/joaiml/orb/datasets/5k_unique}" \
    --split "$GROUP_DIR/processed/${SPLIT:-orb5k_split.json}" \
    --workers 12 "$@"
