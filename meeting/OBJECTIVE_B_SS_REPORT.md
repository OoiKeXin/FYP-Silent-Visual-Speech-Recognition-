# Objective B: Scheduled-Sampling Comparison

## Research Question

Objective B studies exposure bias in the Transformer decoder. During teacher-forcing training, the decoder receives the correct previous token. During inference, it must use its own previous prediction. Scheduled sampling reduces this mismatch by progressively replacing some correct decoder inputs with model predictions.

The probability `p` means:

- `p = 0.0`: every previous decoder token comes from ground truth.
- `p = 0.4737`: approximately 47% predicted tokens and 53% ground-truth tokens.
- `p = 1.0`: every previous decoder token comes from the model.

## Compared Strategies

| Run | Schedule | Purpose |
|---|---|---|
| Teacher-forcing baseline | `p = 0` | Establish the no-scheduled-sampling baseline. |
| Full scheduled sampling | Ramp from `0` to `1.0` | Test complete exposure to the model's own predictions. |
| Capped scheduled sampling | Warmup at `0`, ramp to `0.4737`, then hold | Test whether partial teacher forcing keeps training stable. |
| Fixed scheduled sampling | `p = 0.4737` from the beginning | Test whether probability alone is sufficient without a curriculum. |

The capped schedule currently being tested is approximately:

```text
Epochs 1-6:   p = 0
Epochs 7-15:  p gradually increases
Epoch 16+:    p = 0.4737
```

## Historical Results

These results used the earlier CER denominator and repetition-controlled decoding. They are not standard CER and are not directly comparable with the corrected run.

| Strategy | Epochs logged | Historical best epoch | Probability at best epoch | Historical CER |
|---|---:|---:|---:|---:|
| Ramp to `1.0` | 96 | 11 | 0.4737 | 0.7814 |
| Fixed `0.4737` | 96 | 23 | 0.4737 | 0.7982 |
| Ramp to `0.4737` |  |  |  |  |


The historical results suggested that moderate scheduled sampling could be useful. However, the fixed-probability experiment did not reproduce the full-ramp result. Both probability and the order in which it is introduced matter.

## Corrected Evaluation

Current Objective B validation reports:

- Standard corpus CER: `(substitutions + deletions + insertions) / reference characters`.
- Macro CER: average of individual-sample CER values.
- EOS-reached rate.
- Average reference and prediction lengths.
- Separate substitution, deletion, and insertion counts.
- Optional constrained-greedy CER for diagnosis.

Standard greedy CER selects the best checkpoint. Constrained greedy is diagnostic and must be labelled separately.

## Preliminary Capped-Run Observation

At the first reported epoch of the corrected capped run:

| Metric | Standard greedy | Constrained greedy |
|---|---:|---:|
| CER | 2.7684 | 2.2374 |
| EOS reached | 0.0% | 33.1% |
| Average prediction length | 50.00 | 43.80 |

Average reference length was 16.51 characters. Standard greedy produced 4,830 substitutions, 4 deletions, and 13,266 insertions over 6,538 reference characters.

Early high CER is mainly caused by decoder termination and insertion errors. Every standard prediction reached the maximum length of 50 characters. It is too early to judge the capped schedule because the model is still in its teacher-forcing warmup stage.

## Fair Comparison Requirement

The old `0 -> 1.0` checkpoint and new `0 -> 0.4737` checkpoint must use exactly the same corrected evaluator. Keep these settings identical:

- Dataset and validation split.
- Model architecture and pretrained checkpoint.
- Random seed.
- CTC/attention loss weights.
- Optimizer and learning-rate schedule.
- Maximum decoding length.
- Standard greedy decoding rules.
- Standard CER denominator.

Do not present old historical CER and new corrected CER as directly comparable final results.

## Interpretation Guide

- If capped sampling gives lower CER, fewer insertions, and higher EOS rate, full sampling is probably too aggressive.
- If the full schedule gives lower corrected CER, stronger exposure improves autoregressive robustness.
- If both have very high standard CER but much lower constrained CER, decoder repetition and termination matter more than maximum sampling probability.
- If results are similar across three random seeds, scheduled-sampling probability is probably not the main bottleneck.

## Safe Current Conclusion

Scheduled sampling is a valid exposure-bias experiment, but current evidence does not prove that `0.4737` is optimal. Finish the capped run, re-evaluate older checkpoints with the corrected metric, and repeat the main experiments with multiple seeds before making a final claim.