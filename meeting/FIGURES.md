# Objective B Meeting Figures

## Historical Figures

- `figures/01_legacy_cer_curves.png`: validation CER curves for the selected historical runs: ramp to 1.0 and fixed 0.4737.
- `figures/02_legacy_sampling_probability.png`: actual sampling probability for ramp to 1.0 and fixed 0.4737.
- `figures/03_legacy_best_cer_summary.png`: historical best CER, epoch, and probability.

These figures use the earlier nonstandard CER protocol and are labelled as historical. Do not compare their vertical CER values directly with corrected figures.

## Experimental Design

- `figures/04_schedule_design_comparison.png`: intended full-ramp and capped-ramp probability schedules.

## Corrected Preliminary Diagnostic

- `figures/05_preliminary_corrected_epoch1_diagnostics.png`: standard versus constrained CER, EOS rate, sequence lengths, and standard-greedy error counts from corrected epoch 1.

This figure is preliminary because the capped run was still in teacher-forcing warmup.

## Regeneration

Run from the repository root:

```powershell
python meeting/generate_objb_meeting_figures.py
```

The script reads the two selected historical JSON files and writes PNG files into `meeting/figures/`.
