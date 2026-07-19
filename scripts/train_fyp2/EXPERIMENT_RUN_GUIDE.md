# Objective A-D Experiment Run Guide

This guide defines the recommended order, commands, purpose, and outputs for the aligned FYP2 visual speech recognition experiments.

## 1. Experimental Rules

All core runs must use the same controlled configuration:

| Setting | Value |
|---|---:|
| Starting checkpoint | `checkpoints/pretrained/LRS2_V_WER26.1/model.pth` |
| Encoder | 12-layer Conformer |
| Decoder | 6-layer Transformer |
| Macaron feed-forward | Enabled |
| Conformer convolution module | Enabled, kernel 31 |
| Pretrained tensors matched | 767/767 |
| Batch size | 4 |
| Maximum epochs | 100 |
| Base/decoder learning rate | `3e-5` |
| Default encoder LR scale | `0.1` |
| Training loss | `0.3 * CTC + 0.7 * attention` |
| Gradient clipping | 5.0 |
| Seed | 42 |
| Early-stopping metric | Validation loss |
| Early-stopping patience | 5 epochs |
| Checkpoint-selection metric | Validation corpus CER |
| Training-time decoder | Standard greedy |

Only the variable being investigated by an objective should change.

Important rules:

1. Start every independent run from the original LRS2 checkpoint.
2. Do not resume checkpoints produced before the full Conformer modules were enabled.
3. Do not initialize Objective B, C, or D from Objective A's trained checkpoint.
4. Do not enable beam decoding for only one objective when making the main A-D comparison.
5. Keep old results in a separate `pre_alignment` folder if they must be retained.
6. Learning-rate warmup is not currently implemented; do not claim that it was used.

## 2. Environment Preparation

Run commands from the repository root:

```powershell
cd "E:\Y3S3\UCCC3596 PROJECT II\VSR_Strata"
.\.venv\Scripts\Activate.ps1
```

Verify Python and CUDA:

```powershell
python --version
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Confirm that the processed data and pretrained checkpoint exist:

```powershell
Test-Path data\processed\CSLR\Final_Split\train\pt
Test-Path data\processed\CSLR\Final_Split\val\pt
Test-Path checkpoints\pretrained\LRS2_V_WER26.1\model.pth
```

All three commands should return `True`.

## 3. Recommended Run Order

The core experiment consists of eight runs:

1. Objective A teacher-forcing baseline.
2. Objective B fixed scheduled sampling at 0.4737.
3. Objective B scheduled sampling ramped to 0.4737.
4. Objective B scheduled sampling ramped to 1.0.
5. Objective C full freeze with fixed LR.
6. Objective C full freeze with cosine LR.
7. Objective C partial fine-tuning with fixed LR.
8. Objective C partial fine-tuning with cosine LR.
9. Objective D language curriculum.

Run one experiment at a time on a single GPU.

## 4. Objective A: Teacher-Forcing Baseline

### Purpose

Objective A establishes the controlled bilingual Pinyin baseline. The Transformer decoder always receives the correct previous token during training. Its result is the reference for Objectives B-D.

### Command

```powershell
python scripts/train_fyp2/obj_a_train.py `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42
```

### Expected outputs

- Best-CER checkpoint: `outputs/logs/fyp2/obj_a/result/objA_best_cer.pth`
- Training log: `outputs/logs/fyp2/obj_a/result/objA_results.json`
- Epoch checkpoints: `outputs/logs/fyp2/obj_a/result/objA_epochN.pth`

### Research question

> How well does the LRS2-pretrained Conformer learn English, Mandarin Pinyin, and mixed-language lip sequences using ordinary teacher forcing?

## 5. Objective B: Scheduled Sampling

Objective B changes only the decoder-input strategy. Architecture, data, loss, optimizer, scheduler, stopping rule, and seed remain aligned with Objective A.

### Run B1: Fixed scheduled sampling at 0.4737

#### Purpose

Test the previously observed best probability as a constant treatment from the first epoch. This isolates the probability value from the effect of gradually increasing it.

#### Command

```powershell
python scripts/train_fyp2/obj_b_train.py `
  --mode scheduled_sampling `
  --ss_schedule fixed `
  --ss_max_prob 0.4737 `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42 `
  --checkpoint_dir outputs/logs/fyp2/obj_b/result_ss_fixed047 `
  --experiment_log outputs/logs/fyp2/obj_b/result_ss_fixed047/objB_results.json
```

#### Expected outputs

- Best greedy-CER checkpoint: `outputs/logs/fyp2/obj_b/result_ss_fixed047/objB_best_cer.pth`
- Training log: `outputs/logs/fyp2/obj_b/result_ss_fixed047/objB_results.json`
- Epoch checkpoints: `outputs/logs/fyp2/obj_b/result_ss_fixed047/vsr_b_ss_epochN.pth`

### Run B2: Linear ramp capped at 0.4737

#### Purpose

Test whether gradually exposing the decoder to its own predictions reduces exposure bias without making training fully autoregressive.

The sampling probability rises from 0 to 0.4737 between the configured start and end epochs, then remains at 0.4737.

#### Command

```powershell
python scripts/train_fyp2/obj_b_train.py `
  --mode scheduled_sampling `
  --ss_schedule linear `
  --ss_start_epoch 1 `
  --ss_end_epoch 20 `
  --ss_max_prob 0.4737 `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42 `
  --checkpoint_dir outputs/logs/fyp2/obj_b/result_ss_ramp047 `
  --experiment_log outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_results.json
```

#### Expected outputs

- Best greedy-CER checkpoint: `outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_best_cer.pth`
- Training log: `outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_results.json`
- Epoch checkpoints: `outputs/logs/fyp2/obj_b/result_ss_ramp047/vsr_b_ss_epochN.pth`

### Run B3: Linear ramp to full scheduled sampling

#### Purpose

Test whether increasing scheduled sampling to 1.0 causes improvement or instability. This is the comparison needed to justify why the capped probability is preferable.

#### Command

```powershell
python scripts/train_fyp2/obj_b_train.py `
  --mode scheduled_sampling `
  --ss_schedule linear `
  --ss_start_epoch 1 `
  --ss_end_epoch 20 `
  --ss_max_prob 1.0 `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42 `
  --checkpoint_dir outputs/logs/fyp2/obj_b/result_ss_ramp100 `
  --experiment_log outputs/logs/fyp2/obj_b/result_ss_ramp100/objB_results.json
```

### Optional B0: Teacher-forcing implementation check

This run is optional because Objective A already provides the main teacher-forcing baseline. It checks whether Objective B's teacher-forcing mode reproduces a similar training curve.

```powershell
python scripts/train_fyp2/obj_b_train.py `
  --mode teacher_forcing `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42 `
  --checkpoint_dir outputs/logs/fyp2/obj_b/result_teacher_forcing `
  --experiment_log outputs/logs/fyp2/obj_b/result_teacher_forcing/objB_results.json
```

Do not add `--report_beam_cer` to the core training commands. Joint beam decoding is much slower and should be applied consistently during final checkpoint evaluation.

### Objective B beam tuning and final test

#### Purpose

Beam search is a decoding method, not an additional training method. Objective B should therefore finish training and save `objB_best_cer.pth` without running expensive beam search after every epoch. The standalone evaluator then loads that fixed checkpoint, selects decoding settings using validation data, freezes those settings, and evaluates the test split once.

This separation provides three benefits:

1. Training remains faster because epoch validation uses standard greedy decoding.
2. Beam parameters are selected without using test labels.
3. The final test CER represents one fixed model and one fixed decoding configuration.

The evaluator automatically detects whether a checkpoint was produced by the legacy encoder or the current Macaron/CNN Conformer, then requires an exact checkpoint-to-architecture match. It never silently evaluates randomly initialized missing layers.

#### Workflow

1. Train Objective B without `--report_beam_cer`.
2. Select the saved `objB_best_cer.pth` checkpoint.
3. Run a small validation-only smoke test.
4. Tune beam parameters on the complete validation split.
5. Review and accept the selected validation configuration.
6. Run the test stage once without changing any parameter.

#### Beam parameters

| Parameter | Meaning |
|---|---|
| `beam_size` | Number of partial token sequences retained at each decoding step. Larger values explore more alternatives but increase runtime. |
| `ctc_weight` | Contribution of the CTC prefix score. Decoder weight is automatically calculated as `1 - ctc_weight`. |
| `length_bonus` | Adds a score for producing another token. A positive value can reduce overly short predictions. |
| `minlenratio` | Prevents hypotheses from ending before a minimum output length relative to the encoded video length. |
| `maxlenratio` | Limits maximum output length. The default `0.0` uses ESPnet end detection. |

#### Step 1: Validation-only smoke test

This five-sample run checks checkpoint loading, dataset loading, encoder execution, beam decoding, and JSON output. Its CER is only a software diagnostic and must not be reported as an experimental result.

```powershell
python scripts/eval/obj_b_beam_evaluate.py `
  --stage tune `
  --checkpoint outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_best_cer.pth `
  --beam_sizes 3 `
  --ctc_weights 0.3 `
  --length_bonuses 0.2 `
  --minlenratios 0.1 `
  --max_samples 5 `
  --output_dir outputs/logs/fyp2/obj_b/result_ss_ramp047/beam_smoke_test
```

#### Step 2: Tune on the complete validation split

Because joint beam decoding is slow, the practical default grid evaluates four configurations: beam sizes `3,5`, CTC weights `0.1,0.3`, length bonus `0.2`, and minimum-length ratio `0.1`. The evaluator caches encoder outputs once and selects the configuration with the lowest validation corpus CER. Prediction length is used only as a tie-breaker.

Broaden one parameter at a time only if this first pass shows that further tuning is justified. For example, test additional length bonuses if predictions remain much shorter than references.

```powershell
python scripts/eval/obj_b_beam_evaluate.py `
  --stage tune `
  --checkpoint outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_best_cer.pth `
  --output_dir outputs/logs/fyp2/obj_b/result_ss_ramp047/beam_evaluation
```

#### Step 3: Evaluate the test split once

Validation tuning writes `beam_validation_tuning.json`, containing every evaluated configuration and the selected best configuration. After accepting it, run the following command exactly once:

```powershell
python scripts/eval/obj_b_beam_evaluate.py `
  --stage test `
  --checkpoint outputs/logs/fyp2/obj_b/result_ss_ramp047/objB_best_cer.pth `
  --output_dir outputs/logs/fyp2/obj_b/result_ss_ramp047/beam_evaluation
```

#### Expected outputs

| File | Description |
|---|---|
| `beam_validation_tuning.json` | Validation results for every beam configuration and the selected configuration. |
| `beam_test_results.json` | Final test CER, error counts, sequence-length diagnostics, EOS rate, and per-language CER. |
| `beam_evaluation_summary.json` | Combined validation selection and final test result for reporting. |

#### Reporting rules

- Report validation CER as the beam-configuration selection result.
- Report test CER as the final generalisation result.
- Include substitutions, deletions, insertions, average reference/prediction lengths, and per-language test CER.
- Do not modify beam parameters after inspecting test CER.
- Do not repeatedly evaluate the test split to select a better configuration.

## 6. Objective C: Fine-Tuning and Scheduler Strategy

Objective C intentionally changes encoder trainability, encoder LR scale, and post-update LR scheduling. Other settings remain controlled.

### Run C1: Full freeze + fixed LR

#### Purpose

Measure how much the pretrained visual encoder can transfer without changing any encoder weights. Only the decoder and output heads learn.

```powershell
python scripts/train_fyp2/obj_c_train.py `
  --freeze full_freeze `
  --lr_schedule fixed `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42
```

Outputs: `outputs/logs/fyp2/obj_c/full_freeze_fixed/`

### Run C2: Full freeze + cosine LR

#### Purpose

Isolate the effect of cosine LR decay while the encoder remains frozen.

```powershell
python scripts/train_fyp2/obj_c_train.py `
  --freeze full_freeze `
  --lr_schedule cosine `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42
```

Outputs: `outputs/logs/fyp2/obj_c/full_freeze_cosine/`

### Run C3: Partial fine-tuning + fixed LR

#### Purpose

Test whether adapting the pretrained encoder at a smaller learning rate improves bilingual visual representations without scheduler decay.

```powershell
python scripts/train_fyp2/obj_c_train.py `
  --freeze partial_freeze `
  --lr_schedule fixed `
  --encoder_lr_scale 0.1 `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42
```

Outputs: `outputs/logs/fyp2/obj_c/partial_freeze_fixed/`

### Run C4: Partial fine-tuning + cosine LR

#### Purpose

Combine differential encoder fine-tuning with cosine LR decay. This is the Objective C configuration closest to the aligned Objective A baseline.

```powershell
python scripts/train_fyp2/obj_c_train.py `
  --freeze partial_freeze `
  --lr_schedule cosine `
  --encoder_lr_scale 0.1 `
  --epochs 100 `
  --early_stopping_patience 5 `
  --seed 42
```

Outputs: `outputs/logs/fyp2/obj_c/partial_freeze_cosine/`

### Optional plateau runs

Use these only if time permits:

```powershell
python scripts/train_fyp2/obj_c_train.py --freeze full_freeze --lr_schedule plateau --epochs 100 --early_stopping_patience 5 --seed 42
python scripts/train_fyp2/obj_c_train.py --freeze partial_freeze --lr_schedule plateau --encoder_lr_scale 0.1 --epochs 100 --early_stopping_patience 5 --seed 42
```

Because ReduceLROnPlateau has its own patience, report both scheduler LR reductions and training early stopping when interpreting these runs.

## 7. Objective D: Language Curriculum

### Purpose

Test whether learning languages in stages is better than exposing the model to the complete code-switching dataset immediately.

The phases are:

1. 30 epochs: English only.
2. 30 epochs: English and Mandarin.
3. 40 epochs: English, Mandarin, and mixed code-switching.

Validation always uses the complete multilingual validation set.

### Command

```powershell
python scripts/train_fyp2/obj_d_train.py `
  --phase1_epochs 30 `
  --phase2_epochs 30 `
  --phase3_epochs 40 `
  --early_stopping_patience 5 `
  --seed 42
```

### Expected outputs

- Best-CER checkpoint: `outputs/logs/fyp2/obj_d/result/objD_best_cer.pth`
- Training log: `outputs/logs/fyp2/obj_d/result/objD_results.json`
- Epoch checkpoints: `outputs/logs/fyp2/obj_d/result/objD_epochN.pth`

### Important curriculum warning

The current validation-loss early stopping is active throughout the run. If patience is exhausted during Phase 1 or Phase 2, training can stop before the mixed-language phase. For the final curriculum experiment, the preferred design is to monitor validation loss in all phases but enable stopping only in Phase 3, resetting the patience counter at each phase transition.

## 8. Beam Decoding Protocol

Beam search does not change training weights. It should be used after training to evaluate selected checkpoints.

The final comparison should include:

1. Standard greedy CER as the common baseline.
2. Joint CTC-attention beam CER as the main recognition result.

Recommended validation grid:

| Parameter | Values |
|---|---|
| Beam size | 5, 10, 20 |
| CTC decoding weight | 0.1, 0.3 |
| Length bonus | 0.0, 0.3, 0.5 |

Select one configuration using validation CER, prediction length, insertion/deletion balance, and runtime. Lock that configuration before evaluating A-D on the test set.

Objective B currently supports `--report_beam_cer`, but using it only for B would not be a fair A-D comparison. A shared checkpoint-evaluation script should be used for the final results.

## 9. Results to Record

For every run, record:

- objective and run name;
- seed;
- best epoch;
- stopping epoch;
- best validation loss;
- standard greedy corpus CER;
- final beam corpus CER;
- macro CER;
- English CER;
- Mandarin CER;
- mixed-language CER;
- EOS-reached rate;
- average reference and prediction lengths;
- substitutions, deletions, and insertions;
- training time;
- decoding time;
- checkpoint path;
- command used.

## 10. Comparison Logic

Use these comparisons in the report:

| Comparison | Interpretation |
|---|---|
| A vs B1 | Does capped scheduled sampling improve exposure robustness? |
| B1 vs B2 | Is moderate sampling better than fully autoregressive sampling? |
| C1 vs C3 | Does encoder adaptation help compared with complete freezing? |
| C1 vs C2 | Does cosine decay help when the encoder is frozen? |
| C3 vs C4 | Does cosine decay help during differential fine-tuning? |
| A vs best C run | Does an alternative fine-tuning strategy improve the baseline? |
| A vs D | Does language curriculum improve over full-data training? |
| Greedy vs beam | How much error is caused by decoding rather than model training? |

## 11. Reproducibility Confirmation

After identifying the best configuration, rerun it with additional seeds if time permits:

```powershell
--seed 43
--seed 44
```

Report mean CER and standard deviation across seeds 42, 43, and 44. Keep all other settings unchanged.