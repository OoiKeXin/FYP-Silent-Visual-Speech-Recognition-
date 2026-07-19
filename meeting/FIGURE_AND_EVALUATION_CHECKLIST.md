# Figure and Evaluation Checklist

## Required Figures

Create these only after comparable corrected logs are available:

1. Validation CER against epoch for teacher forcing, full sampling, and capped sampling.
2. Scheduled-sampling probability against epoch.
3. EOS-reached rate against epoch.
4. Substitution, deletion, and insertion counts against epoch.
5. Average prediction and reference lengths against epoch.
6. Standard greedy CER versus constrained greedy CER.

Do not put legacy CER and corrected CER on the same comparison graph.

## Final Results Table

For every experiment, report:

- Best corrected standard CER and epoch.
- Scheduled-sampling probability at the best epoch.
- Constrained CER as a diagnostic.
- English, Mandarin, and mixed CER.
- EOS-reached rate.
- Average prediction and reference lengths.
- Substitution, deletion, and insertion counts.
- Random seed.
- Training duration and early-stopping epoch.

## Controlled Evaluation Steps

- [ ] Finish the capped `0 -> 0.4737` run.
- [ ] Preserve its best-CER checkpoint and final JSON.
- [ ] Evaluate the full `0 -> 1.0` best checkpoint with corrected standard greedy.
- [ ] Evaluate teacher forcing with the same evaluator.
- [ ] Verify identical validation samples and maximum decoding length.
- [ ] Record EOS rate and S/D/I counts for every run.
- [ ] Repeat main experiments with seeds 42, 43, and 44.
- [ ] Report mean CER and standard deviation.
- [ ] Generate final figures only from corrected comparable logs.

## Decision Rules

- Prefer capped sampling if it consistently lowers corrected CER and insertions while improving EOS rate.
- Prefer the full schedule if it lowers corrected CER without excessive prediction length.
- If constrained decoding dramatically outperforms standard greedy in every run, prioritize decoder termination or beam search before claiming a scheduled-sampling improvement.