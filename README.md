# Virtual Forest: measuring trees from photos

Group 3, REI504M Cloud Computing and Big Data, University of Iceland, autumn 2026.
Client: **Orb ehf**. Sprint 4 ran from 6 to 22 November 2026 (hand-in 22 November, 23:59).

Measuring trees by hand is slow and expensive. Orb wants to measure trees from photos instead.
This project teaches a computer model to look at **7 photos of a tree** and tell **how thick the
trunk is**. We train it on two supercomputers, DEEP and JURECA, at the Jülich Supercomputing
Centre (JSC) in Germany.

**Where we are now:** with our two-step method (trunk mask model + camera geometry), on 815
synthetic test trees (`dataset_oct26`) the average DBH error is **0.39 cm** (**99%** within
Orb's 3 cm target), down from **3.69 cm** in Sprint 2, and **0.63 cm** (**97%** within 3 cm) on
`dataset_5nov`. For mobile use (US22), a lighter breast-height strip model runs in **0.09 s per
tree** on 4 CPU threads (**1.31 cm** MAE, **90%** within 3 cm on 366 synthetic test trees) and is
used in an Android app (`apps/android/`). On Orb's 47 real Haukadalur trees, with the camera
positions Orb corrected on 19 November, the two-step method measured **41 of 47** trees with a
**1.51 cm** median error (**76%** within 3 cm, Sprint 3 mask model). The phone app's own model and
circle fit, run on a phone on the same photos and camera positions, gave **1.43 cm** median and
**80%** within 3 cm (41 of 47 trees). The app has not been tested in the field yet.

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
| **Training trees** | The trees the model learns from. |
| **Validation trees** | A second group of trees kept aside. The model does not learn from them, but after every epoch we check it on them and keep the best epoch. |
| **Test trees** | A third group of trees kept aside. They are used only once, at the very end, so they give the fairest score on new trees. |
| **Epoch** | One full pass of the model over all training trees. We train for 30 epochs. |
| **Loss function** | A score that tells the model how wrong it is while it learns. Training keeps adjusting the model to make this score smaller. |
| **GPU** | A graphics card. It does the heavy maths of training much faster than a normal processor. |

---

## Results

![Average DBH error on test trees: our model against guessing the average](docs/images/results_dbh_error.png)

### Sprint 3 & 4: Two-step method, mobile model, real trees, scaling & cloud cost

| Stage / Method | Dataset | Test trees | Average error (MAE) | Within 3 cm |
|---|---|---|---|---|
| **Two-step mask + geometry** | `dataset_oct26` (8,531 trees) | 815 | **0.39 cm** | **99%** |
| Guessing the average (26.3 cm) | `dataset_oct26` | 815 | 11.99 cm | 14% |
| **Two-step mask + geometry** | `dataset_5nov` (landscape fix) | 366 | **0.63 cm** | **97%** |
| **Light strip phone model (US22)** | `dataset_5nov` (96 px strip, 0.09 s/tree CPU) | 366 | **1.31 cm** | **90%** |
| **Real photos, two-step method (Sprint 3 mask model), Orb's corrected poses** | Haukadalur (Orb Vision) | 47 (41 measured) | **1.51 cm** (median) | **76%** |
| **Real photos, phone app's model and circle fit, on a phone** | Haukadalur (Orb Vision) | 47 (41 measured) | **1.43 cm** (median) | **80%** |
| Guessing the average (15.1 cm) | Haukadalur | 47 | 6.81 cm (median) | 28% |

- **GPU scaling (US13, JURECA):** DDP reaches **3.68x** speedup on 4 NVIDIA A100 GPUs at global batch 128 (`599.5` vs `162.9` photos/s, 92.0% efficiency; see [docs/US13_US14.md](docs/US13_US14.md)).
- **Cloud cost (US14):** One 20-epoch training run (`57 min 23 s` billed, 0.96 h) costs **$3.51** on GCP/Azure (1x A100), **$21.00** on AWS (8-GPU minimum), or **122 core-hours** on JURECA.
- **Phone apps:** An Android prototype (`TreeDBH` in [apps/android/](apps/android/README.md)) runs the light US22 ONNX model offline on-device; the iPhone version (`TreeScan` in [apps/ios/](apps/ios/README.md)) is ported from it following [apps/IOS_PORT.md](apps/IOS_PORT.md).

### Orb's new dataset with trunk masks (860 trees), 23 October 2026

Since 22 October Orb's data also has a black and white mask of the trunk in every photo. With
Orb's masks and the camera positions alone, the DBH can be measured by geometry, with no training:
in each photo the two edges of the trunk at breast height are two lines from the camera that just
touch the trunk, and the one circle touching all 14 lines is the trunk.

| On 792 one-stem trees | Average error | Middle tree | Within 3 cm |
|---|---|---|---|
| **DBH from Orb's masks by geometry** | **0.24 cm** | **0.10 cm** | **99%** |
| Guessing the average (27.1 cm for every tree) | 11.22 cm | | 13% |

These are Orb's perfect masks. On a phone there is no mask, so a model must first draw it from the
photo: this two-step method is being trained in Sprint 3. Almost all of the remaining error is in two
species (Elder and Yoshino Cherry), and stems of about 1 cm are often too thin to measure.

### Orb's full dataset (5,380 trees), 12 October 2026

The 78 trees with more than one stem were left out, because their list of trunk circles mixes
two trunks. The rest were split by tree into 4,241 training, 530 validation and 531 test trees.

| | Average error | RMSE | Within 3 cm |
|---|---|---|---|
| **Our model, test trees** | **3.69 cm** | **4.78 cm** | **50%** |
| Our model, validation trees | 3.74 cm | 4.96 cm | 51% |
| Guessing the average (26.2 cm for every tree) | 12.59 cm | 15.19 cm | 13% |

The test and validation results are almost the same, so the model works on trees it has not
seen. Training took 2 hours 43 minutes on one graphics card (an NVIDIA V100) on the DEEP
supercomputer (job number 910922).

### Orb's first sample (30 trees), 11 October 2026

The one tree with two stems was left out. The other 29 were split by tree into 19 training,
5 validation and 5 test trees. With so few training trees we tried two changes, each switched on
and off, so four settings in total:

1. using only the part of the trunk around breast height, from the ground to 1.3 m above breast
   height (shown as "±1.3 m" in the table), instead of the whole tree;
2. giving mistakes in the trunk radius an extra penalty (weight 5) while the model learns.

| Run | Trunk part used | Extra weight on radius | Average error | RMSE | Within 3 cm |
|---|---|---|---|---|---|
| 1 | Whole tree | no | 43.45 cm | 58.72 cm | 0% |
| 3 | ±1.3 m | no | 16.02 cm | 24.73 cm | 40% |
| 4 | Whole tree | yes (5) | 10.67 cm | 14.86 cm | 20% |
| 2 | ±1.3 m | yes (5) | **8.61 cm** | **9.76 cm** | 20% |
| Guessing the average (23.1 cm for every tree) | | | 10.46 cm | 12.19 cm | 0% |

Both changes together gave the lowest error. With only 5 test trees, one tree more or less
changes "within 3 cm" by 20 points, so these numbers are rough. The same setting as run 2 on
JURECA (NVIDIA A100) gave 8.33 cm.

**Honest limits of these results**
- These photos are computer-made (rendered in Unreal Engine). Real photos were tested later, in Sprint 4 (see the table above).
- Each setting was trained only once. Repeated runs are needed to know how much results vary.
- On the full dataset, the average error on the validation trees still jumps from epoch to
  epoch: 29.6 cm in epoch 12, 3.74 cm in epoch 26 (the best one) and 11.9 cm in the last epoch.
  The reason: the model draws 64 circles along the trunk, and the DBH is taken from whichever
  circle is closest to breast height. Which circle that is can change from one epoch to the
  next. We keep the best epoch, chosen on the validation trees.
- The position of the trunk is still 14 to 17 cm off. Orb cares most about thickness, so this
  comes later.

---

## How it works, step by step

Green boxes with a solid border are done. White boxes with a dashed blue border are next.

```mermaid
flowchart TB
    S1["Step 1: Read Orb's data<br/>Trees.json into one file,<br/>keep ±1.3 m around<br/>breast height,<br/>64 circles per tree<br/>src/data_parser.py"]
    S2["Step 2: Split the trees<br/>leave out trees with more than one stem,<br/>80% train, 10% validation, 10% test<br/>src/create_split.py"]
    S3["Step 3: Load the photos<br/>7 photos per tree, with small random<br/>changes so the model learns more<br/>src/data/loader.py, augment.py"]
    S4["Step 4: The model<br/>the same image network (ResNet18)<br/>looks at each photo, then all 7 are combined<br/>src/model.py"]
    S5["Step 5: Train and measure<br/>DBH error in cm, compared<br/>with guessing the average<br/>scripts/train.py, src/metrics.py"]
    S6["Step 6: Run on the supercomputer<br/>Slurm jobs on DEEP and JURECA<br/>scripts/*.sbatch"]
    N1["Next: read the DBH<br/>exactly at breast height"]
    N2["Next: give the model the<br/>camera positions and depth maps"]
    N3["Next: faster data loading,<br/>repeated runs, GPU speed tests"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S6 -.-> N1
    S6 -.-> N2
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
    SP2["Sprint 2, done<br/>(until 15 Oct)<br/><br/>Supercomputer access<br/>Full pipeline, steps 1 to 6<br/>Full dataset: 3.69 cm<br/>28 tests,<br/>pipeline code in main"]
    SP3["Sprint 3, done<br/>(until 5 Nov)<br/><br/>Orb's new data<br/>with trunk masks<br/>Mask model + geometry<br/>0.39 cm on 815 trees"]
    SP4["Sprint 4, done<br/>(6 to 22 Nov)<br/><br/>US13/14 GPU scaling & cost<br/>US22 light phone model<br/>Real trees: 1.51 cm median<br/>Android app: 1.43 cm on a phone"]
    SP1 --> SP2 --> SP3 --> SP4
    classDef done fill:#CDEBCD,stroke:#0ca30c,stroke-width:2px,color:#1a1a1a
    classDef next fill:#ffffff,stroke:#2a78d6,stroke-width:2px,stroke-dasharray:6 4,color:#1a1a1a
    class SP1,SP2,SP3,SP4 done
```

**Done (Sprints 1 to 4)**
- Access to the DEEP and JURECA supercomputers for all three members, plus [DATA_CONTRACT.md](DATA_CONTRACT.md).
- Sprint 2 pipeline: end-to-end DBH prediction on 5,380 trees (`3.69 cm` MAE).
- Sprint 3 two-step pipeline: `.tar` packing (`scripts/pack_orb.py`), trunk mask model + circle-fit geometry (`0.39 cm` MAE, `99%` within 3 cm on 815 test trees), species/size breakdown (`scripts/evaluate.py`), trunk centre & multi-view hints (`scripts/make_hints.py`).
- Sprint 4 scaling, mobile & real trees: DDP multi-GPU scaling & cloud cost ([docs/US13_US14.md](docs/US13_US14.md)), lighter breast-height strip phone model (`--arch light --strip`, US22), landscape fix, real Haukadalur trees with Orb's corrected camera positions (two-step method: 1.51 cm median, 76% within 3 cm, 41 of 47 trees), Android app ([apps/android/](apps/android/README.md)), iOS port guide ([apps/IOS_PORT.md](apps/IOS_PORT.md)) and iOS app ([apps/ios/](apps/ios/README.md)).

**Not done yet**
- No live field test: the app has not yet been tested by walking around real trees with a tape measure
  (`apps/android/tools/field_test.py` is ready for it).
- The distance model (one photo, `scripts/train_distance.py`, `scripts/measure_real.py`) gave 2.41 cm median and
  53% within 3 cm on the 47 real trees (no camera positions used). It was rejected for real use and is not in the
  app: on public real trees standing 1.5 to 8 m away it read the distance at about half.

---

## Run it yourself

For a step-by-step guide to running everything on JSC, with what each command does and what to
do when something goes wrong, see **[docs/JSC_GUIDE.md](docs/JSC_GUIDE.md)**.

The repository is private, so a group member must add your GitHub account to it first. When
`git clone` asks for a username and password, type your GitHub username, and paste a personal
access token as the password (GitHub, Settings, Developer settings, Personal access tokens). A
normal GitHub password does not work there.

### On a laptop: run the tests

You need Python 3.11. The first time, install the five packages the project uses (PyTorch is a
large download), then run the tests:

```bash
git clone https://github.com/siggibiggi/rei504m.git
cd rei504m
python -m pip install torch torchvision numpy pillow pytest
python -m pytest -q
```

All 104 tests should pass. On a normal laptop this takes a few minutes. They use small
made-up data, so no Orb data is needed.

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

# step 1: Trees.json to one clean data file (a few minutes).
# About 140 lines starting with WARNING are normal. It worked if the last line is "Done! Data contract fulfilled."
python src/data_parser.py --trees $ORB/Trees.json --out $GROUP_DIR/processed/${USER}_orb5k.npz --max-height 1.3

# step 2: leave out trees with more than one stem and split the rest by tree
python src/create_split.py --npz $GROUP_DIR/processed/${USER}_orb5k.npz --out $GROUP_DIR/processed/${USER}_orb5k_split.json

# steps 3 to 6: train on one GPU (about 3 hours)
DATA_ROOT=$ORB NPZ=${USER}_orb5k.npz SPLIT=${USER}_orb5k_split.json sbatch --time=04:00:00 scripts/deep_train.sbatch --radius-weight 5
```

`sbatch` prints your job number, for example `Submitted batch job 910922`. To see whether the
job is still waiting (PD) or running (R), type `squeue --me`. When the job is no longer in that
list, it has finished. Then show its result. If you logged out in the meantime, run the first
two lines again:

```bash
cd ~/rei504m
GROUP_DIR=$(grep -m1 '^GROUP_DIR=' scripts/deep_train.sbatch | cut -d= -f2)
cat $(ls -td $GROUP_DIR/runs/train_resnet_* | head -1)/summary.json
```

If `summary.json` is missing, the job stopped early. Its log, `runs/slurm-rei504m_train-<job number>.out`
in the group folder, shows why.

Good to know:
- The files behind the 3.69 cm result are `processed/orb5k_v2.npz` and
  `processed/orb5k_split.json` in the group folder. Do not overwrite them. The commands above
  use your own user name in the file names (`${USER}_orb5k`), so nobody overwrites anyone else.
- Orb's photos are read where they are. They are never copied, and data never goes into Git.
- Each run saves `summary.json` (errors and settings), `history.json` (every epoch) and
  `best.pt` (the best model) in `runs/` in the group folder.
- JURECA (project `training2654`, NVIDIA A100) can also train, with `scripts/jureca_train.sbatch`,
  but only on Orb's 30-tree sample. Orb's full dataset is only on DEEP. JURECA's GPU computers
  have no internet, so the job uses a saved copy of the ResNet18 starting weights in the group
  folder.

---

## What is in this repository

| Path | What it does |
|---|---|
| `src/data_parser.py` | Step 1: reads Orb's `Trees.json` and writes one clean data file |
| `src/create_split.py` | Step 2: finds trees with more than one stem and splits the rest into train, validation and test |
| `src/data/loader.py` | Step 3: loads the 7 photos per tree for a small group of trees at a time (8 on DEEP), using several processor cores at once |
| `src/data/augment.py` | Small random changes to the photos (light, blur, noise, dropped views) |
| `src/data/dummy.py` | Made-up data in the right format, for tests |
| `src/model.py` | Step 4: the model (ResNet18 on each photo, then combined). Also a first loss function with the overlap rule, which is tested but not used in training yet |
| `src/metrics.py` | DBH error in cm, RMSE, within 3 cm, guessing the average |
| `scripts/train.py` | Step 5: the loss function used in training (with extra weight on the radius); trains, keeps the best epoch, tests, writes the results |
| `scripts/*.sbatch` | Step 6: jobs for the DEEP and JURECA supercomputers |
| `scripts/evaluate.py` | DBH error of a finished run by species and by tree size |
| `src/data/orb.py` | Orb's new `.tar` datasets: reads single files without unpacking, tree names, the split that never changes |
| `scripts/pack_orb.py` | Packs a `.tar` dataset into two big files for fast training |
| `src/seg_model.py` | The trunk mask model (`TrunkSegNet`: ResNet18 or light US22 phone model with U-Net decoder) |
| `scripts/train_seg.py` | Trains the trunk mask model and measures DBH on test trees (`--eval-only`, `--hints`, `--init`, `--arch light`, `--strip`) |
| `scripts/make_hints.py` | Multi-view hints: the first model's masks of all 7 photos and the cameras give a 3D trunk (lean and taper too), drawn back into every photo as a 4th input channel |
| `scripts/old_model_on_orb.py` | Prepares the new dataset in the old format, so the Sprint 2 model can be measured on the same test trees |
| `scripts/eval_old_dataset.py` | The trained mask model on the old dataset's 531 test trees, to compare with the Sprint 2 model on the same trees |
| `scripts/check_projection.py` | Checks that Orb's camera numbers line up with the photos and masks |
| `scripts/mask_geometry.py` | The geometry: the trunk circle at breast height (DBH and centre) from 7 masks and the cameras; also measures Orb's masks |
| `scripts/model_size_speed.py` | Model size and speed on a CPU, for the phone question (US19/US22) |
| `scripts/train_distance.py` | Distance model: predicts camera-to-trunk distance from one photo and its trunk mask (for real photos without poses) |
| `scripts/measure_real.py` | Measures DBH on Orb's real photos combining camera-pose geometry and the distance model |
| `scripts/finetune_real.py` | 5-fold cross-validation fine-tuning of the distance model on real tree photos |
| `scripts/benchmark_gpu.py` | Multi-GPU DDP training throughput benchmark on JURECA/DEEP (US13) |
| `scripts/benchmark_table.py` | Builds the scaling markdown table from GPU benchmark JSON outputs |
| `scripts/training_cost.py` | Computes cloud vs. JURECA core-hour cost from a finished run's `summary.json` (US14) |
| `scripts/depth_check.py` | Older datasets: is the rendered trunk as thick as its circle in Trees.json? (from Orb's depth images) |
| `tests/` | 104 automatic unit/pipeline tests |
| `DATA_CONTRACT.md` | The agreed format of the data passed from one step of the pipeline to the next |
| `apps/` | The phone app: `apps/android/` (TreeDBH, measures a real tree's DBH on the phone), `apps/ios/` (TreeScan, the same app on an iPhone) and `apps/IOS_PORT.md` (guide for the iOS version) |
| `docs/JSC_GUIDE.md` | Step-by-step guide to running the whole pipeline on JSC |
| `docs/US13_US14.md` | Multi-GPU DDP scaling results (US13) and cloud cost comparison (US14) |
| `docs/images/` | Pictures used in this README |

---

## Team

| Member | Main work |
|---|---|
| Soukaïna Mahboub Mehboub | Project manager. Data loader, augmentation, two-step pipeline, real-tree evaluation, Android app (`TreeDBH`), JSC jobs, Sprint 3 and 4 docs |
| Sigurður Kjartansson | Sprint 2 model & loss functions, model tests, Sprint 2 documents, lighter phone strip model (US22) |
| Óli Þorbjörn Guðbjartsson | `Trees.json` parser & ±1.3 m split, parser tests, overlap loss integration, multi-GPU DDP scaling (US13) & cloud cost (US14), iOS app prototype |

How we work: everyone works on their own branch (their own copy of the code), and code changes
reach `main`, the shared version, only through a pull request that another member reviews. We
meet in a call every Saturday.
