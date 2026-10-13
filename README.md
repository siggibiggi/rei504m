# Virtual Forest: Tree Parameter Prediction

Group 3 project for REI504M (Cloud Computing and Big Data) with Orb ehf.
The pipeline predicts the trunk (a chain of circles) and the diameter at breast height (DBH)
of a tree from 7 rendered photos. The data format between the parts is fixed in
[DATA_CONTRACT.md](DATA_CONTRACT.md).

## The pipeline

| Step | File | Owner |
|---|---|---|
| Trees.json to processed npz + split | `src/data_parser.py`, `src/create_split.py` | Óli |
| Batches for the model (dummy data, loader, augmentation) | `src/data/` | Soukaïna |
| Model and loss | `src/model.py` | Siggi |
| Training, DBH error in cm, comparison with guessing the average | `scripts/train.py`, `src/metrics.py` | Soukaïna |
| Cluster jobs | `scripts/*.sbatch` | Soukaïna |

## HPC

Main system: **DEEP** (JSC), project `joaiml`, partition `ml-gpu` (NVIDIA V100 16 GB).
JURECA (project `training2654`, NVIDIA A100 40 GB) works too, with the `jureca_*.sbatch` scripts.

Code lives in each member's own home folder (one git copy per person). Data and results live
in the group folder on scratch (see DATA_CONTRACT.md, section 6). Data never goes into Git.

### Setup on DEEP

```bash
git clone https://github.com/siggibiggi/rei504m.git
cd rei504m
module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2
```

### Run a training job on DEEP

From the repo folder:

```bash
sbatch scripts/deep_train.sbatch                                         # sample v1, plain loss
NPZ=sample_v2.npz sbatch scripts/deep_train.sbatch --radius-weight 5     # sample v2 + radius weight
```

`NPZ`, `SPLIT` and `DATA_ROOT` choose the data; everything after the script name goes to
`train.py`. Each run writes `summary.json` (val and test DBH error, guess-the-average
baseline, settings), `history.json` and `best.pt` to `runs/train_<model>_<job>/`, and the job
output to `runs/slurm-rei504m_train-<job>.out`, in the group folder.

## Tests

On a laptop, with Python 3.11, `torch`, `torchvision`, `numpy`, `pillow` and `pytest`:

```bash
python -m pytest -q
```
