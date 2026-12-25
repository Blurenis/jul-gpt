# Experimental protocol

The primary question is whether broad French rap training helps a randomly initialized decoder model predict unseen Jul songs. The default Study pipeline uses the published JuL assignments. A scored row is a song, and detected variants of a JuL song remain in the same partition. The broad pilot excludes target songs and their known matches; it tests transfer from other French rap before adaptation on JuL. The fixed split seed is 42. The optimizer seeds are 11, 23 and 37. These choices precede inspection of test scores. Repeating seeds estimates initialization and training variability on this split. It does not create additional independent test songs.

| Arm | First phase | Second phase | Supervised prediction budget |
|---|---|---|---:|
| A | Fit a character 5-gram on target train | — | One pass over training text |
| B | Random initialization, target train | — | 204,800 |
| C | Random initialization, broad train | Target train | 409,600 |
| B-matched | Random initialization, target train | Target train | 409,600 |
| B-half | Random initialization, half the target training songs | — | 204,800 |

Model C versus B tests the practical value of adding a pre-training phase. C versus B-matched is the primary transfer contrast. Both two-phase arms reset the optimizer and scheduler at the same transition and start phase two from the final first-phase weights. B-half is a data-volume sensitivity analysis. The primary tokenizer is kept fixed for this arm, so this measurement conditions on tokenizer exposure to the full target training corpus. The ablation with a broad-trained tokenizer is a separate experiment that needs its own B and C pair.

## Outcomes and decision rule

Score all fixed final checkpoints on the same target test songs, using the same lossless byte BPE for B, B-half, B-matched and C. Compare pooled negative log probability divided by the total UTF-8 bytes and by ln(2). Include the probability of EOS once per song and treat BOS as given. Lower bits per byte (BPB) means the model assigned more probability to these texts. The sign of C minus B-matched is the primary effect. An interval spanning zero is inconclusive. The pooled estimate gives long songs more influence. Token perplexity is interpretable only within a common tokenization. For lossy tokenizers report unknowns and token loss separately.

Use paired bootstrap resampling of song IDs and retain pairing across model runs. Related versions can make song-level intervals too narrow; do not interpret them as independent groups. Report seed-specific values, their mean and sample SD, and distinguish song resampling uncertainty from seed and catalog uncertainty. Inspect validation loss without changing the registered pilot. Use validation alone for future model selection. A subsequent tuned study requires a fresh confirmation set if this test set has influenced design decisions.

## Capacity and budgets

The fixed pilot uses context 128, width 128, three decoder blocks, four heads, a 512-wide MLP, dropout 0.1 and tied input/output token weights. Each phase performs 200 AdamW updates at 1,024 supervised positions per update. Peak learning rate is 0.0003 with ten warmup steps and cosine decay to 10% of peak. Both arms use the same initialization distribution and seeds. Checkpoint at 50-step intervals. Trainable parameter totals are computed from the instantiated model. The useful-token budget is matched. Padding and hardware throughput may still differ and are logged.

The approximate matrix-multiply training work is 6 × parameters × training tokens FLOPs, excluding attention's quadratic term, validation, padding and sampling. FP32 weights, gradients and two Adam moments require about 16 bytes per trainable scalar before activations. The score matrices scale with batch × heads × context². Measure peak allocated GPU memory and elapsed time on the actual device before scaling the preset.

## Secondary questions

1. Compare character, ordinary BPE and byte BPE using held-out target validation round trips, vocabulary size, encoding speed and tokens per song. The primary choice of byte BPE was fixed for losslessness and a finite 256-byte alphabet. Fitting merges on target train gives both GPT arms identical lexical exposure.
2. Record broad validation loss immediately before and after fine-tuning, using the same broad validation sample. An increase indicates a loss of predictive performance on that sample. It cannot establish the biological or cognitive mechanism sometimes implied by “forgetting.”
3. Use identical neutral prompts and decoding seeds for every model. Score only the continuation. Compare both distributional distance to target and overlap with available training texts. A low stylistic distance can coexist with memorization or incoherent output. Character and subword generation budgets produce different output lengths, which can affect diversity and overlap.
4. Evaluate human judgments separately using blind presentation, anchored scales and inter-rater agreement. Treat machine proxies as descriptive evidence until human ratings are collected.

## Interpretation limits

Language and genre are dataset labels. Artist credits may include collaborators, song transcriptions reflect annotators, and a random split estimates performance within this collection and time span. A temporal split and a broader panel of artists would test generalization. A shared genre alone cannot isolate artist identity from common French usage or production period. A chronologically pre-trained external model would need a separate contamination assessment.
