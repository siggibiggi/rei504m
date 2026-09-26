# Virtual Forest: Tree Parameter Prediction

Group 3 project for REI504M (Cloud Computing and Big Data) with Orb ehf.
This pipeline predicts trunk geometry from synthetic renders.

## HPC Cluster

**machine:** [tbd]
**partition:** [tbd]
**gpu quota:** [tbd]

### setup
1. clone repo to cluster.
2. `conda env create -f environment.yml`
3. `conda activate virtual_forest`

### How to run a training job
1. put `Trees.json` and the `images/` folder into the `data/` directory.
2. `sbatch scripts/train.slurm`
