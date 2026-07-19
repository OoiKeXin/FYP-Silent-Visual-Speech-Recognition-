# Supervisor Talking Points

## Short Explanation

1. The Transformer decoder is trained with correct previous tokens but uses its own predictions during testing. This creates exposure bias.
2. Objective B progressively gives the decoder its own previous predictions during training.
3. The full experiment increases prediction probability to `1.0`. The capped experiment stops near `0.4737`, retaining about 53% ground-truth guidance.
4. This tests whether complete autoregressive exposure is beneficial or too unstable.
5. Earlier runs suggested their best historical result occurred when probability was near `0.47`, but fixing it from epoch 1 was not better. This motivated warmup followed by a capped ramp.
6. CER evaluation was corrected. Old and new CER cannot be directly compared until old checkpoints are re-evaluated.
7. Current diagnostics show early high CER is dominated by insertions because the decoder does not produce EOS and continues to maximum length.

## Suggested Verbal Summary

> I am comparing two scheduled-sampling intensities. The first gradually removes teacher forcing until the decoder uses only its own predictions. The second introduces predicted tokens gradually but stops at approximately 47%, retaining some correct-token guidance. This tests whether full exposure improves robustness or causes unstable sequence generation. I also corrected CER evaluation and now report EOS rate, prediction length, and insertion, deletion, and substitution errors. The final comparison will use the same corrected evaluator for every checkpoint.

## Likely Questions

### Why can CER exceed 1.0?

Standard CER divides all character errors by reference characters. If the decoder generates many extra characters, insertion errors can exceed reference length and produce CER above 100%.

### Why not report the old CER near 0.78?

The old calculation included insertions in the denominator and used repetition-controlled decoding. It underestimated insertion-heavy errors and is not directly comparable with corrected standard CER.

### Why test 0.4737?

The historical full-ramp run reached its best historical CER when scheduled-sampling probability was approximately 0.4737. This is a candidate probability, not a proven optimum.

### Why use warmup?

Immediate predicted-token exposure gives an untrained decoder its own mistakes. Warmup lets it learn basic token relationships first.

### Why report constrained greedy?

It is diagnostic. A large improvement over standard greedy indicates repetition and EOS failure. Standard greedy remains the primary metric.

### What is needed for the final conclusion?

Finish the capped run, re-evaluate compared checkpoints with the corrected evaluator, include teacher forcing, and repeat key settings with multiple seeds.