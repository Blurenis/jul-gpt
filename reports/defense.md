# Oral defense

Suggested timing for a 12-minute presentation by Jérémie Ondzaghe, Léo Merville and Prathmesh Singh Chouhan.

| Minutes | Presenter | Evidence to show | Claim to defend |
|---|---|---|---|
| 0–2 | Jérémie | Research question, A/B/C/B-matched design | Adding an entire training phase changes both data and budget |
| 2–4 | Jérémie | Corpus attrition, split audit, EDA | The held-out unit is an independent song group under stated duplicate criteria |
| 4–6 | Léo | Mask, tensor shapes and tokenizer table | Shared byte BPE gives B and C the same representation and covers unseen spellings |
| 6–8 | Léo | Loss curves, stage counters, broad probe | Separate the effects of supervised tokens, fine-tuning and domain exposure |
| 8–10 | Prathmesh | BPB intervals and paired contrasts | Interpret effect direction, magnitude, seed variation and conditional uncertainty |
| 10–12 | Prathmesh | Style, overlap, human protocol, rights | Define the scope of the evidence and one experiment that could change the conclusion |

### Questions students should be ready to answer

**Why keep an n-gram if it has no semantic representation?** A short-context estimator tests how much the fixed corpus rewards local character regularities. Its out-of-sample score is a substantive result even if the Transformer is more expressive.

**How could leakage survive an ID-based split?** A remix can have another ID, a copied lyric can appear under a different artist, and a featured verse can recur. Show the global grouping policy, the exclusion of target-linked groups from broad training, and the limitations of finite overlap thresholds.

**Why can a lower perplexity be misleading?** It averages surprise per model token. A character and a BPE unit encode different amounts of text. Convert total loss to bits per original UTF-8 byte on the same songs, and require a lossless encoding.

**What does the causal mask block?** At position i, the logit for the next ID can depend only on positions up to i. Altering a later input in the test changes no earlier logits.

**Does the matched arm prove a universal transfer effect?** It isolates the choice of first-phase training pool under this model, sample scheme, split and budget. Artist count, lexical mix and content diversity co-vary within the broad corpus.

**How does the paired interval differ from a seed error bar?** A bootstrap draw resamples the same song indices for both arms. Variation across optimizer seeds is reported separately. Neither interval accounts for choosing a different artist or historical period.

**Could an original sample still sound unlike rap?** Yes. Lack of a long exact match measures one form of novelty. A nonsensical continuation can score well on novelty, and a common expression can match by chance. Human judgments and frequency comparisons address other aspects.

**What if the broad-domain validation loss rises after fine-tuning?** Quantify the change on the same broad probe and check the target behavior. It is evidence of specialization or forgetting under that probe. A separate retention run would test possible causes.

**Which comparison isolates data size?** B-half versus B uses the same architecture and number of prediction targets with fewer unique target songs. The tokenizer still knows the full target-training vocabulary. A second version with a subset-trained vocabulary would answer a different question.

**Why publish neither the best continuation nor the checkpoint?** The dataset's license field is unknown. Generated passages can repeat source text, and a checkpoint can encode such passages. The reproducible code and aggregate evidence can be assessed independently.
