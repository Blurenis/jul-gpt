# Human blind rating of the final models

The continuations of the three final models were rated blind by a human, with the rubric and the tools of [human_evaluation.md](human_evaluation.md). This first round has **one rater, a member of the team**; the protocol asks for at least three raters, so agreement between raters is not available yet (sheets 2 and 3 are ready).

## Setup

| Item | Value |
|---|---|
| Models | n-gram (character 5-gram), GPT L JuL only, GPT L French rap then JuL (final) |
| Prompts | the 4 neutral prompts of `julgpt.evaluation.PROMPTS` |
| Decoding | seeds 101 and 202, temperature 0.9, top-p 0.95, 160 new tokens for the GPTs; 400 characters for the n-gram, which generates characters |
| Length | every continuation cut to at most 300 characters at a word boundary, so that length does not reveal the model |
| Copy screen | `julgpt.overlap.audit_outputs` against `target_train` and `broad_train`, before rating |
| Packet | `scripts/human_eval.py prepare --raters 3 --seed 3112`, conditions labelled X, Y, Z, order shuffled for each sheet |
| Rater | one fluent French speaker who knows French rap, member of the team, who saw only the shuffled sheet (prompt and continuation) until the scores were saved |
| Summary | `scripts/human_eval.py summarize` |

Following the protocol, a prompt and seed block is dropped for every model as soon as one model is flagged for copying. The JuL-only GPT was flagged on 2 of its 8 continuations, so 6 of 8 blocks remain: 18 rated continuations, 6 per model.

## Copy screen (8 continuations per model, before rating)

| Model | Flagged | Longest exact match with a training song (characters) | Longest match (words) |
|---|---:|---:|---:|
| n-gram | 0 / 8 | 17 to 20 | 3 to 4 |
| GPT L, JuL only | 2 / 8 | 26 to 131 | 5 to 40 |
| GPT L, French rap then JuL (final) | 0 / 8 | 22 to 28 | 4 to 6 |

This matches the official test run ([test-transfer.md](test-transfer.md)): only the JuL-only GPT reproduces long passages of its training songs.

## Scores (1 to 5, mean over 6 continuations, median in brackets)

| Dimension | n-gram | GPT L, JuL only | GPT L, final |
|---|---:|---:|---:|
| Coherence | 1.00 (1) | 2.00 (2) | 2.33 (2) |
| Grammar | 1.00 (1) | 2.67 (3) | 3.00 (3) |
| French rap characteristics | 1.83 (2) | 3.33 (3) | 2.83 (3) |
| Rhythm | 1.17 (1) | 3.17 (3) | 3.17 (3) |
| Perceived originality | 2.00 (2) | 2.67 (3) | 2.83 (3) |
| Overall quality | 1.00 (1) | 2.50 (2.5) | 2.33 (2) |

## Reading

- Both GPTs are clearly better than the n-gram on every dimension. Every n-gram continuation got the lowest overall score; most are unreadable, with invented words and broken syntax.
- The final model and the JuL-only GPT are not separable with 6 continuations each: the gaps are at most 0.5 point and go in both directions (the final model is better on grammar, coherence and originality, the JuL-only GPT on rap characteristics; rhythm is equal).
- The comparison favours the JuL-only GPT: its two copied continuations, which would have looked like real JuL lyrics, are excluded by the copy screen.
- The case for the final model therefore rests on the test set (-0.416 bits per byte against the JuL-only GPT, [test-transfer.md](test-transfer.md)) and on the copy screen (0 of 8 flagged against 2 of 8), not on this rating.

## Errors of the final model (its 8 continuations)

| Failure | Count | Description |
|---|---:|---|
| Loops | 4 / 8 | a line or a short phrase repeated three times or more; in the worst case one line comes back six times in a row |
| Grammar breaks | 8 / 8 | wrong verb forms, missing words or agreement errors in at least one line, meaning usually recoverable |
| Invented words | 1 / 8 | two non-existent words in one continuation |
| No idea held beyond one or two lines | 8 / 8 | the 6 rated continuations score 2 or 3 for coherence |
| Copying | 0 / 8 | longest exact match with a training song: 28 characters |

No generated text is published, see [data_rights.md](data_rights.md).

## Limits

- One rater, so no agreement between raters can be computed (`summarize` reports kappa only with two or more filled sheets).
- The rater belongs to the team that built the models; the rating is blind, but the n-gram is easy to recognize even without labels.
- 6 continuations per model and one training seed per model: differences under one point mean nothing.
