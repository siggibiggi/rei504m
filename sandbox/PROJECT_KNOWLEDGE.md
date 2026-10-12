# Project Knowledge Base
*This file contains the context I've gathered about the project so I can assist you better without needing to re-read everything.*

## 1. Project Context
- **Course**: REI504M Cloud Computing and Big Data, Group 3
- **Project**: Virtual Forest: Tree Parameter Prediction
- **Client**: Orb ehf
- **Project Manager**: Soukaïna Mahboub Mehboub
- **Team Members**: Siggi, Oli Gudbjartsson, Soukaïna
- **Current Phase**: Sprint 2 

## 2. Environment & Execution
- **Local Machine**: No execution or environment setup (no conda). Scripts are pushed to the `siggibiggi` branch and run on the cluster.
- **Cluster**: Jupyter-JSC, System JURECA, project `training2654`.
- **Hardware**: A100 40GB GPUs.
- **Permissions**: Use `umask 007` when creating files so the group can access them.

## 3. Data & Paths (JURECA)
- **Base Path**: `/p/scratch/training2654/rei504m_group3/data_bcc7993822f8`
- **Directories**:
  - `raw/`: Orb dataset (`Trees.json` + images)
  - `processed/`: Saved outputs (e.g., `sample_v1.npz`, `split_v1.json`)
  - `runs/`: Training results
- **Data Formatting Quirks (Important!)**:
  - `Trees.json` uses `"Centre"`, not `"Center"` (e.g., `"X=0.080 Y=-1.538 Z=-0.113"`).
  - Camera location uses the same format.
  - Rotation uses `RotationQuaternionW/X/Y/Z`.
  - In scripts processing images, the dictionary key is `"views"`, not `"images"`.

## 4. Sprint 2 Goals
- **US2**: Parse `Trees.json`.
- **US3**: Clip at ground level, resample to 64 circles.
- **Data Prep**: Turn Orb's raw data into one clean file.

## 5. Document Generation
- Use `python-docx` for `.docx` files, `Mermaid CLI` for diagrams, and `matplotlib` for charts.
- Follow the visual specifications exactly as laid out in the house style guide.
