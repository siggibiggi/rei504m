# Running the pipeline on JSC: a plain-English guide

This guide shows how our code and data are organised on the DEEP supercomputer at the Jülich
Supercomputing Centre (JSC), and how to go from Orb's full dataset of 5,380 trees to the final
result, step by step. You type a few commands; the supercomputer does the rest.

**Time needed:** about 10 minutes of typing, then about 3 hours of waiting while the
supercomputer trains the model. You do not need to stay logged in while it trains.

---

## 1. Where everything lives

Three places matter on DEEP:

```mermaid
flowchart LR
    ORB["Orb's full dataset<br/>5,380 trees: Trees.json,<br/>photos and depth maps<br/>(read only, never copied)"]
    CODE["Your copy of our code<br/>~/rei504m<br/>(from GitHub)"]
    GROUP["Our private group folder<br/>raw/ processed/<br/>runs/ torch_cache/"]
    CODE -- "reads" --> ORB
    CODE -- "writes data files<br/>and results" --> GROUP
    classDef box fill:#DDE9F6,stroke:#31708f,color:#12303f
    class ORB,CODE,GROUP box
```

| Place | Where | What is in it |
|---|---|---|
| **Your copy of the code** | `~/rei504m` in your home folder | The code from GitHub. Each member has their own copy. |
| **Orb's full dataset** | `/p/scratch/joaiml/orb/datasets/5k_unique` | Orb's data: `Trees.json` (the true trunk of every tree) and 75,320 files (7 photos and 7 depth maps per tree). We only read it. |
| **Our group folder** | on DEEP scratch, private to the three of us | Everything we make. Its exact path is written in `scripts/deep_train.sbatch`, so you never have to type it. |

Inside the group folder:

| Folder | What is in it |
|---|---|
| `raw/` | Orb's first sample (30 trees). Never edit it. |
| `processed/` | Clean data files made by the pipeline (`.npz`) and the train / validation / test splits (`.json`). |
| `runs/` | One folder per training run with its results, plus the log of every job. |
| `torch_cache/` | The ResNet18 starting weights, downloaded once and reused by every job. |

Scratch space is deleted after 90 days without use, and it is not backed up. Copy important
results (for example the `summary.json` files) to your own computer.

---

## 2. First time only: get ready

You need a JSC account that is a member of the course project `joaiml`.

**a) Open a terminal on DEEP.** Go to Jupyter-JSC, start a lab on DEEP with the LoginNode
(no GPU is needed for this), and open a Terminal.

**b) Let the whole group read your files.** This makes every file you create readable and
writable by the group. Run it once:

```bash
echo 'umask 007' >> ~/.bashrc
source ~/.bashrc
```

**c) Get the code.** The repository is private, so a group member must add your GitHub account
first. When git asks for a password, paste a GitHub personal access token (GitHub, Settings,
Developer settings, Personal access tokens), not your normal password. The first line makes git
remember the token, so you only type it once.

```bash
git config --global credential.helper store
git clone https://github.com/siggibiggi/rei504m.git ~/rei504m
```

---

## 3. Every time: run the whole pipeline

### Step A: go to the code, update it, load the tools

```bash
cd ~/rei504m
git pull
module load Stages/2024 GCCcore/.12.3.0 PyTorch/2.1.2 torchvision/0.16.2
GROUP_DIR=$(grep -m1 '^GROUP_DIR=' scripts/deep_train.sbatch | cut -d= -f2)
ORB=/p/scratch/joaiml/orb/datasets/5k_unique
```

- `git pull` downloads the newest code from GitHub.
- `module load ...` loads Python and PyTorch on DEEP.
- `GROUP_DIR=...` reads the path of our group folder from the job script.
- `ORB=...` remembers where Orb's dataset is.

These two names (`GROUP_DIR`, `ORB`) are forgotten when you log out. After logging in again,
run Step A again.

### Step B: turn Orb's data into one clean file (a few minutes)

```bash
python src/data_parser.py --trees $ORB/Trees.json --out $GROUP_DIR/processed/${USER}_orb5k.npz --max-height 1.3
```

This reads `Trees.json` for all 5,380 trees, keeps the part of each trunk around breast height
(1.3 m below to 1.3 m above), describes each trunk with 64 circles, and saves everything in one
file named after you (`${USER}` is your JSC user name).

You will see about 140 lines starting with `WARNING`. They are normal: the parser double-checks
Orb's numbers and reports small differences. It worked if the last line is
`Done! Data contract fulfilled.`

### Step C: split the trees (a few seconds)

```bash
python src/create_split.py --npz $GROUP_DIR/processed/${USER}_orb5k.npz --out $GROUP_DIR/processed/${USER}_orb5k_split.json
```

This leaves out the 78 trees with more than one stem (their circle list mixes two trunks), then
splits the rest by tree: 80% to learn from, 10% to choose the best epoch, 10% for the final test.
It always uses the same random seed (42), so everyone gets the same split. You should see:

```
Left out 78 multi-stem trees (sideways jump > 0.3 m)
train: 4241 trees
val: 530 trees
test: 531 trees
```

### Step D: send the training job to a GPU

```bash
DATA_ROOT=$ORB NPZ=${USER}_orb5k.npz SPLIT=${USER}_orb5k_split.json sbatch --time=04:00:00 scripts/deep_train.sbatch --radius-weight 5
```

This does not train on the login node. It asks the supercomputer for one GPU for up to 4 hours
and puts the job in the queue. The job loads the photos straight from Orb's folder, trains the
model for 30 epochs, keeps the best epoch and tests it. It answers with your job number, for
example `Submitted batch job 910922`.

### Step E: wait and watch

```bash
squeue --me
```

`PD` means the job is waiting for a GPU, `R` means it is running. When the job is no longer in
the list, it has finished. You can log out in the meantime.

To watch the training live (one line per epoch, about 5.5 minutes each), use the job number
from Step D in place of 910922:

```bash
tail -f $GROUP_DIR/runs/slurm-rei504m_train-910922.out
```

Press `Ctrl+C` to stop watching. This does not stop the job.

### Step F: see the result

```bash
tail -n 3 $(ls -t $GROUP_DIR/runs/slurm-rei504m_train-*.out | head -1)
```

This shows the last 3 lines of the newest job log, for example:

```
TEST (531 trees): DBH MAE 3.69 cm, RMSE 4.78 cm, within 3 cm 50%
GUESS AVERAGE (26.2 cm for every tree): DBH MAE 12.59 cm, RMSE 15.19 cm, within 3 cm 13%
Results in .../runs/train_resnet_910922
```

The newest log may be someone else's job. If several people train at the same time, use your
own job number as in Step E.

---

## 4. Reading the results

**The two lines that matter:**
- **TEST** is how our model does on 531 trees it never saw while learning.
- **GUESS AVERAGE** is what you get by giving every tree the same average thickness. Our model
  must be clearly better than this.

| Number | Meaning | Better when |
|---|---|---|
| DBH MAE | On average, how far our trunk thickness is from the true one, in cm | lower |
| RMSE | Like MAE, but big misses count more | lower |
| within 3 cm | The share of trees where we are at most 3 cm off (Orb's target is about 3 cm) | higher |

**The run folder** `runs/train_resnet_<job number>/` keeps three files:

| File | What is in it |
|---|---|
| `summary.json` | All settings and all results: validation and test errors, the guess-the-average numbers, the best epoch, the GPU used and the training time |
| `history.json` | The training loss and the validation error after every epoch |
| `best.pt` | The trained model from the best epoch |

To read the whole summary:

```bash
cat $GROUP_DIR/runs/train_resnet_910922/summary.json
```

---

## 5. Repeat the exact 3.69 cm run

The data files behind our reported result are already in the group folder, so you can skip
Steps B and C. After Step A:

```bash
DATA_ROOT=$ORB NPZ=orb5k_v2.npz SPLIT=orb5k_split.json sbatch --time=04:00:00 scripts/deep_train.sbatch --radius-weight 5
```

On 14 October we checked that Steps B and C on the `main` branch rebuild exactly these two files.
Never overwrite `orb5k_v2.npz` or `orb5k_split.json`.

**Quick test on the small sample first (a few minutes):** this uses Orb's 30-tree sample in
`raw/` and checks that everything works before you start a 3-hour job.

```bash
NPZ=sample_v2.npz sbatch scripts/deep_train.sbatch --radius-weight 5
```

---

## 6. When something goes wrong

| What you see | What to do |
|---|---|
| `git clone` or `git pull` asks for a password and refuses it | Use a GitHub personal access token as the password, not your normal password (section 2c). |
| `python: No module named torch` or `numpy` | You skipped the `module load` line. Run Step A again. |
| `No such file or directory` with `$GROUP_DIR` in it | You logged in again and the names were forgotten. Run Step A again. |
| `Permission denied` when writing to the group folder | Run the `umask 007` step (section 2b) and log in again. |
| About 140 `WARNING` lines in Step B | Normal. Only the last line matters. |
| The job stays `PD` for a long time | The GPUs are busy. Wait; it starts by itself. |
| The job ended but there is no TEST line | Read the end of the job log (Step E, `tail -n 30` instead of `tail -f`). The error is usually there. If it says the time limit was reached, ask for more time with `--time`. |

---

## 7. Good habits

- Run `git pull` before every run, so you use the newest code.
- Use your own file names (`${USER}_...`). Never overwrite someone else's files or the originals
  behind the reported result.
- Data and results stay on the supercomputer. Never put data into Git.
- Copy important results to your own computer: scratch files are deleted after 90 days without
  use.
- The GPU time of `joaiml` is shared by the whole course. Test on the small sample first and do
  not start the same long job twice.
