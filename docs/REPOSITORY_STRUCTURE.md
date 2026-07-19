# Repository Structure

This repository is organised for Visual Speech Recognition (VSR) experiments, with training scripts, data utilities, documentation, references, and archived legacy code separated by purpose.

## Top-Level Layout

```text
VSR_Strata/
├── README.md
├── LICENSE
├── requirements.txt
├── .env
├── .vscode/
├── configs/
├── data/
├── checkpoints/
├── outputs/
├── references/
├── docs/
├── scripts/
├── src/
├── archive/
└── vendor/
```

## Folder Purposes

| Path | Purpose |
|---|---|
| `configs/` | Hydra and model `.ini` configuration files. |
| `data/` | Raw and processed datasets. Large dataset files should stay here and usually remain untracked. |
| `checkpoints/` | Pretrained and trained model checkpoint files. |
| `outputs/` | Generated logs, reports, plots, and experiment outputs. |
| `references/` | Papers, external assets, and reference tools. |
| `docs/` | Project documentation and developer notes. |
| `scripts/data/` | Dataset inspection, preprocessing, splitting, moving, and label-packing utilities. |
| `scripts/train/` | Original training objective scripts. |
| `scripts/train_fyp2/` | Current FYP2 training objectives A-F and training README. |
| `scripts/eval/` | Evaluation, inference, and testing scripts. |
| `scripts/report/` | Plotting and result visualisation scripts. |
| `src/vsr_strata/` | Package source namespace for future reusable project modules. |
| `archive/` | Legacy scripts kept for reference only. |
| `vendor/` | Vendored third-party code such as local ESPnet components. |

## Important Training Area

The active FYP2 training work is stored in:

```text
scripts/train_fyp2/
├── obj_a_train.py
├── obj_b_train.py
├── obj_c_train.py
├── obj_e_train.py
├── obj_f_train.py
├── legacy_training/obj_d_train.py
└── README.md
```

## Data Utility Area

Dataset helper scripts are stored in:

```text
scripts/data/
├── cslr_preprocessing.py
├── cslr_utils.py
├── inspect_data.py
├── pack_cslr_labels.py
└── other dataset management helpers
```

Common examples:

```powershell
python scripts/data/cslr_utils.py --stats
python scripts/data/cslr_utils.py --validate
python scripts/data/pack_cslr_labels.py --split_root data/processed/CSLR/Final_Split
```

## Documentation Area

Preprocessing documentation is stored in:

```text
docs/preprocessing/
├── PREPROCESSING_GUIDE.md
└── PREPROCESSING_SUMMARY.md
```

Quick developer reference:

```text
docs/QUICK_REFERENCE.md
```

## Organisation Notes

- Root folder now keeps only project-level essentials: `README.md`, `LICENSE`, `requirements.txt`, environment/config metadata, and major directories.
- Python utilities that operate on data are grouped under `scripts/data/`.
- Training code remains separated into original scripts and FYP2 scripts to preserve experiment history.
- Legacy Objective D code is kept under `legacy_training/` instead of the previous misspelled `legacy_trainng/` folder.
- Generated Python cache files were removed because they can be recreated automatically.
