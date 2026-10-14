# Virtual Forest: measuring trees from photos

Group 3, REI504M Cloud Computing and Big Data, University of Iceland, autumn 2026.
Client: **Orb ehf**. Last updated: 14 October 2026 (end of Sprint 2).

Measuring trees by hand is slow and expensive. Orb wants to measure trees from photos instead.
This project teaches a computer model to look at **7 photos of a tree** and tell **how thick the
trunk is**. The training runs on the supercomputers of the Jülich Supercomputing Centre (JSC).

**Where we are now:** on 531 test trees the model has never seen, its answer is on average
**3.69 cm** off. Simply guessing the average tree size is **12.59 cm** off. Half of the trees
are measured within 3 cm.

---

## The idea in one picture

```mermaid
flowchart LR
    A["7 photos of one tree,<br/>taken from different sides"] --> B["Our model<br/>looks at all 7 photos together"]
    B --> C["The shape of the trunk<br/>as 64 circles stacked<br/>along the trunk"]
    C --> D["The trunk thickness<br/>at breast height (DBH)"]
    classDef box fill:#DDE9F6,stroke:#31708f,color:#12303f
    class A,B,C,D box
```

**Words used in this README**

| Word | Meaning |
|---|---|
| **DBH** | *Diameter at breast height*: how thick the trunk is, 1.3 m above the ground. Foresters use it to estimate how much wood a tree has. |
| **Average error** (MAE) | On average, how far our answer is from the true DBH, in cm. Lower is better. |
| **RMSE** | Like the average error, but big misses count more. Lower is better. |
| **Within 3 cm** | The share of trees where our answer is at most 3 cm off. Higher is better. |
| **Guessing the average** | The simplest possible "model": give every tree the average DBH of the training trees. A useful model must beat it. |
| **Test trees** | Trees kept aside. The model never sees them while it learns, so they show how it does on new trees. |
| **Epoch** | One full pass of the model over all training trees. We train for 30 epochs. |

---

## Results

![Average DBH error on test trees: our model against guessing the average](docs/images/results_dbh_error.png)

### Orb's full dataset (5,380 trees), 12 October 2026

The 78 trees with two stems were left out. The rest were split by tree into
4,241 training, 530 validation and 531 test trees.

| | Average error | RMSE | Within 3 cm |
|---|---|---|---|
| **Our model, test trees** | **3.69 cm** | **4.78 cm** | **50%** |
| Our model, validation trees | 3.74 cm | 4.96 cm | 51% |
| Guessing the average (26.2 cm for every tree) | 12.59 cm | 15.19 cm | 13% |

The test and validation results are almost the same, so the model works on trees it has not
seen. Training took 2 hours 43 minutes on one NVIDIA V100 GPU on DEEP (job 910922).

### Orb's first sample (29 trees), 11 October 2026

With only 19 training trees we compared four settings. Two changes helped most: keeping only
the part of the trunk around breast height (±1.3 m), and giving the trunk radius extra weight
when the model learns.

| Run | Trunk part used | Extra weight on radius | Average error | RMSE | Within 3 cm |
|---|---|---|---|---|---|
| 1 | Whole tree | no | 43.45 cm | 58.72 cm | 0% |
| 3 | ±1.3 m | no | 16.02 cm | 24.73 cm | 40% |
| 4 | Whole tree | yes (5) | 10.67 cm | 14.86 cm | 20% |
| 2 | ±1.3 m | yes (5) | **8.61 cm** | **9.76 cm** | 20% |
| | Guessing the average | | 10.46 cm | 12.19 cm | 0% |

With only 5 test trees, one tree more or less changes "within 3 cm" by 20 points, so these
numbers are rough. The same setting as run 2 on JURECA (NVIDIA A100) gave 8.33 cm.

**Honest limits of these results**
- The photos are computer-made (rendered in Unreal Engine). Real photos are not tested yet.
- Each setting was trained only once. Repeated runs are needed to know how much results vary.
- The DBH number still jumps between epochs (29.6 cm in epoch 12, 3.74 cm in the best epoch),
  because it is read from whichever predicted circle is closest to breast height. We keep the
  best epoch, chosen on the validation trees.
- The position of the trunk is still 14 to 17 cm off. Orb cares most about thickness, so this
  comes later.

---

## How it works, step by step

Green boxes with a solid border are done. White boxes with a dashed blue border are next.

```mermaid
flowchart TB
    S1["Step 1: Read Orb's data<br/>Trees.json to one clean data file,<br/>keep ±1.3 m around breast height,<br/>64 circles per tree<br/>src/data_parser.py"]
    S2["Step 2: Split the trees<br/>leave out two-stem trees,<br/>80% train, 10% validation, 10% test<br/>src/create_split.py"]
    S3["Step 3: Load the photos<br/>7 photos per tree, small random changes<br/>so the model learns more from each tree<br/>src/data/loader.py, augment.py"]
    S4["Step 4: The model<br/>the same image network (ResNet18)<br/>looks at each photo, then all 7 are combined<br/>src/model.py"]
    S5["Step 5: Train and measure<br/>DBH error in cm, compared<br/>with guessing the average<br/>scripts/train.py, src/metrics.py"]
    S6["Step 6: Run on the supercomputer<br/>Slurm jobs on DEEP and JURECA<br/>scripts/*.sbatch"]
    N1["Next: read the DBH exactly<br/>at breast height"]
    N2["Next: give the model the camera<br/>positions and depth maps"]
    N3["Next: faster data loading,<br/>repeated runs, GPU speed tests"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S4 -.-> N2
    S5 -.-> N1
    S6 -.-> N3
    classDef done fill:#CDEBCD,stroke:#0ca30c,stroke-width:2px,color:#1a1a1a
    classDef next fill:#ffffff,stroke:#2a78d6,stroke-width:2px,stroke-dasharray:6 4,color:#1a1a1a
    class S1,S2,S3,S4,S5,S6 done
    class N1,N2,N3 next
```

---

## What is done and what is next

```mermaid
flowchart LR
    SP1["Sprint 1, done<br/>(until 24 Sep)<br/><br/>Requirements and plan<br/>Orb's sample analysed"]
    SP2["Sprint 2, done<br/>(until 15 Oct)<br/><br/>Supercomputer access<br/>Full pipeline, steps 1 to 6<br/>Full dataset: 3.69 cm<br/>28 tests, all code in main"]
    SP3["Sprint 3, next<br/>(until 5 Nov)<br/><br/>Stable DBH reading<br/>Camera positions and depth maps<br/>Faster loading, repeated runs"]
    SP4["Sprint 4<br/>(until 12 Nov)<br/><br/>GPU speed and cloud cost<br/>Final report, handover to Orb"]
    SP1 --> SP2 --> SP3 --> SP4
    classDef done fill:#CDEBCD,stroke:#0ca30c,stroke-width:2px,color:#1a1a1a
    classDef next fill:#ffffff,stroke:#2a78d6,stroke-width:2px,stroke-dasharray:6 4,color:#1a1a1a
    class SP1,SP2 done
    class SP3,SP4 next
```

**Done (Sprints 1 and 2)**
- Access to the DEEP and JURECA supercomputers for all three members.
- A written agreement on the data format between all parts ([DATA_CONTRACT.md](DATA_CONTRACT.md)).
- Every step of the pipeline above, tested with 28 automatic tests.
- First results on Orb's sample, then on Orb's full dataset of 5,380 trees.
- All code merged into the `main` branch through reviewed pull requests (13 and 14 October).

**Next: Sprint 3 (until Gate 3 on 5 November)**
- Read the DBH exactly at breast height, so results stop jumping between epochs.
- Give the model the camera positions and the depth maps, so it knows how far away the tree is.
- Pack the data into a few big files, so training is faster.
- Train each setting several times with different random seeds.
- Check the accuracy by tree size and by species.
- Start measuring training speed on more GPUs.
- Use the overlap rule (trunk circles must not cut through each other) during training.

**Then: Sprint 4 (until Gate 4 on 12 November)**
- Training speed on more GPUs, and what the same training would cost in a public cloud.
- If time allows: test on real photos from Orb's camera, and predict tree height.
- Final report and handover to Orb.

---

## Run it yourself

### On a laptop: run the tests

You need Python 3.11 with `torch`, `torchvision`, `numpy`, `pillow` and `pytest`.

```bash
git clone https://github.com/siggibiggi/rei504m.git
cd rei504m
python -m pytest -q
```

All 28 tests should pass in under a minute. They use small made-up data, so no Orb data is needed.

### On DEEP: the whole pipeline on Orb's full dataset

You need a JSC account in the course project `joaiml`. Log in to DEEP, then:

```bash
# get the code (only the first time), then load Python and PyTorch
git clone https://github.com/siggibiggi/rei504m.git
cd rei504m
module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2

# where things are: our private group folder (its path is in the job script) and Orb's data
GROUP_DIR=$(grep -m1 '^GROUP_DIR=' scripts/deep_train.sbatch | cut -d= -f2)
ORB=/p/scratch/joaiml/orb/datasets/5k_unique

# step 1: Trees.json to one clean data file (a few minutes)
python src/data_parser.py --trees $ORB/Trees.json --out $GROUP_DIR/processed/my_orb5k.npz --max-height 1.3

# step 2: leave out two-stem trees and split the rest by tree
python src/create_split.py --npz $GROUP_DIR/processed/my_orb5k.npz --out $GROUP_DIR/processed/my_orb5k_split.json

# steps 3 to 6: train on one GPU (about 3 hours)
DATA_ROOT=$ORB NPZ=my_orb5k.npz SPLIT=my_orb5k_split.json sbatch --time=04:00:00 scripts/deep_train.sbatch --radius-weight 5
```

Check the job with `squeue --me`. When it is done, show the result of the newest run:

```bash
cat $(ls -td $GROUP_DIR/runs/train_resnet_* | head -1)/summary.json
```

Good to know:
- The files behind the 3.69 cm result are `processed/orb5k_v2.npz` and
  `processed/orb5k_split.json` in the group folder. Do not overwrite them; use new names
  (like `my_orb5k` above) when you try something.
- Orb's photos are read where they are. They are never copied, and data never goes into Git.
- Each run saves `summary.json` (errors and settings), `history.json` (every epoch) and
  `best.pt` (the best model) in `runs/` in the group folder.
- JURECA (project `training2654`, NVIDIA A100) works too, with `scripts/jureca_train.sbatch`.
  Its GPU nodes have no internet, and Orb's full dataset is only on DEEP.

---

## What is in this repository

| Path | What it does |
|---|---|
| `src/data_parser.py` | Step 1: reads Orb's `Trees.json` and writes one clean data file |
| `src/create_split.py` | Step 2: finds two-stem trees and splits the rest into train, validation and test |
| `src/data/loader.py` | Step 3: loads the 7 photos per tree in batches, on several CPU cores at once |
| `src/data/augment.py` | Small random changes to the photos (light, blur, noise, dropped views) |
| `src/data/dummy.py` | Made-up batches in the right format, for tests |
| `src/model.py` | Step 4: the model (ResNet18 on each photo, then combined) and its loss functions |
| `src/metrics.py` | DBH error in cm, RMSE, within 3 cm, guessing the average |
| `scripts/train.py` | Step 5: trains, keeps the best epoch, tests, writes the results |
| `scripts/*.sbatch` | Step 6: jobs for the DEEP and JURECA supercomputers |
| `tests/` | 28 automatic tests |
| `DATA_CONTRACT.md` | The agreed data format between all parts |
| `docs/images/` | Pictures used in this README |

---

## Team

| Member | Main work |
|---|---|
| Soukaïna Mahboub Mehboub | Project manager. Data loader, augmentation, training and evaluation, supercomputer jobs |
| Sigurður Kjartansson | Model, loss functions, model tests, Sprint 2 documents |
| Óli Þorbjörn Guðbjartsson | Reading Orb's data, the ±1.3 m trunk part, the train / validation / test split |

How we work: everyone works on their own branch, and code reaches `main` only through a pull
request that another member reviews. We meet in a call every Saturday.
