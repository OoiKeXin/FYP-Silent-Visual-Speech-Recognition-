# FYP2 Training Scripts

This folder contains the second-stage training experiments for the Visual Speech Recognition (VSR) FYP project. The main research goal is to improve bilingual / code-switching lip-reading performance on CSLR-style English-Mandarin data.

The experiments are organised as objectives. Each objective tests one training hypothesis while keeping the dataset, base model, validation protocol, and CER-based early stopping as consistent as possible.

## Common Training Setup

All active FYP2 scripts use the same general pipeline:

1. Load preprocessed lip video tensors from `.pt` files.
2. Load token labels and original text labels from `.npz` files.
3. Build an ESPnet-style VSR model with:
   - 3D convolution front-end
   - ResNet visual feature extractor
   - 12-layer Conformer encoder
   - Transformer decoder for Objectives A-E
   - CTC head for all objectives
4. Load the LRS2 pretrained checkpoint unless `--resume` is used.
5. Train using the selected objective strategy.
6. Validate using validation CER.
7. Save the best model when validation CER improves.

Default processed CSLR data location:

```text
data/processed/CSLR/Final_Split/train/pt
data/processed/CSLR/Final_Split/train/npz
data/processed/CSLR/Final_Split/val/pt
data/processed/CSLR/Final_Split/val/npz
```

Default pretrained checkpoint:

```text
checkpoints/pretrained/LRS2_V_WER26.1/model.pth
```

## Shared Early Stopping Rule

FYP2 uses patient CER-based early stopping:

```text
--min_epochs 20
--early_stopping_patience 12
```

Meaning:

- Training will not stop before epoch 20.
- After epoch 20, validation CER is monitored.
- If validation CER improves, the best checkpoint is saved.
- If validation CER does not improve for 12 consecutive epochs, training stops.

Lower CER is better.

## Common Outputs

Each script prints progress to the terminal, including:

```text
Train Loss
Validation Loss
Validation CER
English CER
Mandarin CER
Mixed CER
Early stopping status
Best checkpoint path
```

Best checkpoints are stored under:

```text
checkpoints/fyp/obj_*/
```

Training logs are stored under:

```text
outputs/logs/fyp2/
```

Some scripts also save epoch checkpoints in the current working directory, for example:

```text
vsr_objA_epoch1.pth
vsr_objE_epoch1.pth
vsr_objF_epoch1.pth
```

For cleaner experiment management, run training from the repository root.

## Objective A: Pinyin Bridge Baseline

File:

```text
scripts/train_fyp2/obj_a_train.py
```

Purpose:

Objective A tests whether Mandarin Pinyin romanisation can share one compact Latin-style vocabulary with English. This is the baseline experiment for bilingual code-switching VSR.

Training method:

- LRS2 pretrained encoder
- Shared English/Pinyin vocabulary
- Teacher forcing during training
- Hybrid CTC + Attention loss
- Autoregressive greedy decoding during validation
- Per-language CER reporting

Recommended command:

```powershell
python scripts/train_fyp2/obj_a_train.py --epochs 100
```

Expected output files:

```text
checkpoints/fyp/obj_a/fyp2_objA_best.pth
outputs/logs/fyp2/objA_results.json
```

Use this result as the main baseline for comparing later objectives.

## Objective B: Teacher Forcing vs Scheduled Sampling

File:

```text
scripts/train_fyp2/obj_b_train.py
```

Purpose:

Objective B tests whether scheduled sampling reduces exposure bias. Exposure bias happens when the model is trained with ground-truth previous tokens but must use its own predicted tokens during validation or inference.

Modes:

```text
teacher_forcing
scheduled_sampling
```

Teacher forcing command:

```powershell
python scripts/train_fyp2/obj_b_train.py --mode teacher_forcing --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_b/fyp2_objB_tf_best.pth --experiment_log outputs/logs/fyp2/objB_teacher_forcing_results.json
```

Scheduled sampling command:

```powershell
python scripts/train_fyp2/obj_b_train.py --mode scheduled_sampling --epochs 100 --ss_start_epoch 1 --ss_end_epoch 20 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_b/fyp2_objB_ss_best.pth --experiment_log outputs/logs/fyp2/objB_scheduled_sampling_results.json
```

Expected output files:

```text
checkpoints/fyp/obj_b/fyp2_objB_tf_best.pth
checkpoints/fyp/obj_b/fyp2_objB_ss_best.pth
outputs/logs/fyp2/objB_teacher_forcing_results.json
outputs/logs/fyp2/objB_scheduled_sampling_results.json
```

Compare the validation CER of both modes to see whether scheduled sampling improves realistic decoding.

## Objective C: Fine-Tuning Strategy Comparison

File:

```text
scripts/train_fyp2/obj_c_train.py
```

Purpose:

Objective C compares how much of the pretrained encoder should be updated during bilingual fine-tuning.

Four main runs:

| Run | Freeze Setting | LR Schedule | Meaning |
|---|---|---|---|
| 1 | `full_freeze` | `fixed` | Freeze encoder, train decoder/head only |
| 2 | `full_freeze` | `cosine` | Freeze encoder with cosine LR decay |
| 3 | `partial_freeze` | `fixed` | Train encoder slowly with fixed LR |
| 4 | `partial_freeze` | `cosine` | Train encoder slowly with cosine LR decay |

Commands:

```powershell
python scripts/train_fyp2/obj_c_train.py --freeze full_freeze --lr_schedule fixed --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_c/fyp2_objC_full_freeze_fixed_best.pth
```

```powershell
python scripts/train_fyp2/obj_c_train.py --freeze full_freeze --lr_schedule cosine --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_c/fyp2_objC_full_freeze_cosine_best.pth
```

```powershell
python scripts/train_fyp2/obj_c_train.py --freeze partial_freeze --lr_schedule fixed --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_c/fyp2_objC_partial_freeze_fixed_best.pth
```

```powershell
python scripts/train_fyp2/obj_c_train.py --freeze partial_freeze --lr_schedule cosine --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_c/fyp2_objC_partial_freeze_cosine_best.pth
```

Expected output files:

```text
checkpoints/fyp/obj_c/*.pth
outputs/logs/fyp2/objC_*.json
```

The best run is the one with the lowest validation CER, especially mixed-language CER.

## Objective D: Pretraining Language Comparison

Current file location:

```text
scripts/train_fyp2/legacy_training/obj_d_train.py
```

Purpose:

Objective D compares whether the pretrained encoder source language matters. It tests English-pretrained LRS2 against Mandarin-pretrained CMLR.

LRS2 command:

```powershell
python scripts/train_fyp2/legacy_training/obj_d_train.py --pretrain_label lrs2 --pretrain_encoder checkpoints/pretrained/LRS2_V_WER26.1/model.pth --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_d/fyp2_objD_lrs2_best.pth --experiment_log outputs/logs/fyp2/objD_lrs2_results.json
```

CMLR command:

```powershell
python scripts/train_fyp2/legacy_training/obj_d_train.py --pretrain_label cmlr --pretrain_encoder data/external/benchmarks/CMLR/models/CMLR_V_WER8.0/model.pth --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz --best_model_path checkpoints/fyp/obj_d/fyp2_objD_cmlr_best.pth --experiment_log outputs/logs/fyp2/objD_cmlr_results.json
```

Expected output files:

```text
checkpoints/fyp/obj_d/fyp2_objD_lrs2_best.pth
checkpoints/fyp/obj_d/fyp2_objD_cmlr_best.pth
outputs/logs/fyp2/objD_lrs2_results.json
outputs/logs/fyp2/objD_cmlr_results.json
```

Note: the CMLR pretrained checkpoint must exist before running the CMLR experiment.

## Objective E: Language Curriculum Training

File:

```text
scripts/train_fyp2/obj_e_train.py
```

Purpose:

Objective E tests whether training from easier language samples to harder mixed-language samples improves code-switching recognition.

Curriculum:

1. Phase 1: English only
2. Phase 2: English + Mandarin
3. Phase 3: English + Mandarin + Mixed

Recommended 100-epoch command:

```powershell
python scripts/train_fyp2/obj_e_train.py --phase1_epochs 30 --phase2_epochs 30 --phase3_epochs 40 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz
```

Expected output files:

```text
checkpoints/fyp/obj_e/fyp2_objE_best.pth
outputs/logs/fyp2/objE_results.json
```

Objective E is useful if Objective A plateaus early, because curriculum learning may help the model learn stable visual-phoneme alignment before mixed-language decoding.

## Objective F: CTC-Only Baseline

File:

```text
scripts/train_fyp2/obj_f_train.py
```

Purpose:

Objective F is inspired by the CSLR benchmark paper. It tests whether a simpler CTC-only pipeline can reduce CER compared with the hybrid CTC+Attention model.

Important difference from Objectives A-E:

- No teacher forcing
- No Transformer decoder loss
- No autoregressive validation
- Uses encoder + CTC head only
- Uses CTC greedy collapse decoding

Recommended command:

```powershell
python scripts/train_fyp2/obj_f_train.py --epochs 100 --train_video_dir data/processed/CSLR/Final_Split/train/pt --train_token_dir data/processed/CSLR/Final_Split/train/npz --val_video_dir data/processed/CSLR/Final_Split/val/pt --val_token_dir data/processed/CSLR/Final_Split/val/npz
```

Expected output files:

```text
checkpoints/fyp/obj_f/fyp2_objF_best.pth
outputs/logs/fyp2/objF_results.json
```

Use Objective F to answer whether the more complex autoregressive decoder is actually helping, or whether CTC-only recognition is more stable for this dataset.

## Suggested Experiment Order

Recommended order for presentation and experimentation:

1. Objective A: baseline Pinyin bridge result.
2. Objective B: compare teacher forcing vs scheduled sampling.
3. Objective C: choose best fine-tuning strategy.
4. Objective E: test curriculum learning.
5. Objective F: compare against CTC-only decoding.
6. Objective D: compare LRS2 vs CMLR pretraining after the CMLR checkpoint is ready.

## How To Explain To Lecturer

A short explanation:

> My FYP2 training folder contains a controlled set of VSR experiments. Objective A is the baseline using a shared English/Pinyin vocabulary with hybrid CTC+Attention training. Objective B studies exposure bias by comparing teacher forcing and scheduled sampling. Objective C compares encoder fine-tuning strategies. Objective D compares English and Mandarin pretrained encoders. Objective E tests curriculum learning from monolingual to mixed-language samples. Objective F is a CTC-only baseline inspired by the CSLR benchmark paper. All objectives use validation CER with a 20-epoch warmup and patience of 12, and they save the best checkpoint when CER improves.

Main comparison metric:

```text
Validation CER
English CER
Mandarin CER
Mixed CER
```

The most important final metric is mixed-language CER because the project targets code-switching visual speech recognition.

## Resume Training

Each script supports `--resume`.

Example:

```powershell
python scripts/train_fyp2/obj_a_train.py --resume checkpoints/fyp/obj_a/fyp2_objA_best.pth --epochs 100
```

When `--resume` is used, the script loads the given checkpoint instead of loading the pretrained LRS2 checkpoint.

## Environment Reminder

Use Python 3.10, not Python 3.14.

Recommended setup:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Run scripts from the repository root:

```powershell
cd "E:\Y3S3\UCCC3596 PROJECT II\VSR_Strata"
```

## FYP Answer

Which method gives the lowest overall CER?
Which method gives the best mixed-language CER?
Does scheduled sampling help?
Does curriculum help?
Does CTC-only beat hybrid decoding?

## Optional: Pack Labels for Faster Loading

The default dataset stores each sample as:

```text
one .pt video tensor + one .npz label file
```

This is simple, but loading thousands of small `.npz` files can slow down training. To reduce label-loading overhead, use the label packing script:

```text
scripts/data/pack_cslr_labels.py
```

This script keeps videos as individual `.pt` files but packs all labels in a split into one `labels.pt` file.

Pack train labels:

```powershell
python scripts/data/pack_cslr_labels.py --pt_dir data/processed/CSLR/Final_Split/train/pt --npz_dir data/processed/CSLR/Final_Split/train/npz --output data/processed/CSLR/Final_Split/train/labels.pt
```

Pack validation labels:

```powershell
python scripts/data/pack_cslr_labels.py --pt_dir data/processed/CSLR/Final_Split/val/pt --npz_dir data/processed/CSLR/Final_Split/val/npz --output data/processed/CSLR/Final_Split/val/labels.pt
```

Pack test labels:

```powershell
python scripts/data/pack_cslr_labels.py --pt_dir data/processed/CSLR/Final_Split/test/pt --npz_dir data/processed/CSLR/Final_Split/test/npz --output data/processed/CSLR/Final_Split/test/labels.pt
```

The packed file contains:

```text
sample key
video .pt path
original .npz path
token_ids
real_label
token_str
language group: english / mandarin / mixed / unknown
number of tokens
```

Expected output example:

```text
Packed labels saved to: data/processed/CSLR/Final_Split/train/labels.pt
Samples: 1818
Language counts: {'english': ..., 'mandarin': ..., 'mixed': ..., 'unknown': ...}
```

Important: the FYP2 training scripts now automatically use `labels.pt` when it exists in the split folder. If `labels.pt` is missing, they safely fall back to the original per-sample `.npz` loading.


