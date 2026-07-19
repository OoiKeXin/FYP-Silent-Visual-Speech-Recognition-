# Objective B Scheduled-Sampling Meeting Package

Prepared on 16 July 2026 for discussion with the FYP supervisor.

## Files

- `OBJECTIVE_B_SS_REPORT.md`: research motivation, current evidence, interpretation, and reporting plan.
- `SUPERVISOR_TALKING_POINTS.md`: a short speaking script and likely questions.
- `ss_experiment_comparison.csv`: experiment table to update when corrected evaluations finish.
- `FIGURE_AND_EVALUATION_CHECKLIST.md`: required figures and controlled comparison procedure.
- FIGURES.md: figure descriptions, status labels, and regeneration command.
- generate_objb_meeting_figures.py: reusable plotting script.
- igures/: five generated presentation figures.

## Current Status

The capped scheduled-sampling run (`0 -> 0.4737`) is still running. Two epoch checkpoints existed when this package was prepared, but the final `objB_results.json` had not yet been written.

Older runs used a different CER calculation and constrained decoding. Their values are historical observations only and must not be directly compared with corrected standard-greedy CER.