# Project Context
Course: REI504M Cloud Computing and Big Data, Group 3
Project: Virtual Forest: Tree Parameter Prediction
Client: Orb ehf

# Environment & Execution Rules
- Do NOT execute code or attempt to set up environments (like Conda) on the local machine.
- All code execution and training happens on the Jupyter-JSC cluster using A100 40GB GPUs.
- Generate and save scripts to the local directory. I will push them to my branch (`siggibiggi`) via PRs and pull them on the cluster to run.
- When creating files on the cluster, assume `umask 007` is used for group read/write access.

# Data & Paths
- JURECA scratch folder: `/p/scratch/training2654/rei504m_group3/data_bcc7993822f8`
- Subfolders: `raw/` (Trees.json, images), `processed/` (sample_v1.npz, split_v1.json), `runs/` (training results).
- `Trees.json` specifics: Use the key "Centre" (not "Center"). Camera rotation uses Quaternions (W/X/Y/Z).
- Dictionary keys: Use "views" instead of "images" in memory/loading scripts.

# Document Generation
- Use `python-docx` to format word documents, Mermaid CLI for diagrams, and matplotlib for charts.
- Follow the exact structural templates provided and apply the visual specifications from the local style guide markdown file.
