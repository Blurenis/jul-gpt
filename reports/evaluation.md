# Evaluation and model comparison

## What the baseline predicts

Model A estimates the probability of the next Unicode scalar or end-of-song symbol from the preceding characters. The default order is five, so it sees at most four preceding characters. Each song starts with four virtual start symbols. The start symbol cannot be emitted. Every training song adds one end-of-song count. Contexts never cross songs.

Let (c(h,x)) count character (x) after context (h) and (c(h)) count all observations of (h). Starting from a uniform distribution over 1,112,064 Unicode scalar values plus one end symbol, the model recursively interpolates each suffix:

$$
p(x\mid h)=\frac{c(h,x)+\alpha p(x\mid \mathrm{suffix}(h))}{c(h)+\alpha}.
$$

For the empty context, the shorter distribution is uniform. Zero-count contexts back off exactly. The default pseudo-count mass is five. The Unicode support gives unseen accents, emoji and scripts a positive probability without replacing them with a single unknown symbol. It makes the language model a uniquely decodable account of the original text. The unseen probability is small and can penalize a novel character strongly. The character baseline has no training seed. Replicating its scores for paired comparisons with multiple GPT seeds adds no independent training observations.

## Likelihood and uncertainty

All systems score the frozen target test IDs. For each song, the scorer records summed negative log-likelihood (L_i), the number of predictions (T_i) including EOS, and the number of bytes (B_i) in the UTF-8 encoded cleaned text. Token cross-entropy is (sum L_i / sum T_i). Perplexity is its exponential. Compare perplexities only inside a single tokenization contract. For models whose encoding round-trips the actual held-out text, report

$$
\mathrm{BPB}=\frac{\sum_i L_i}{\log(2)\sum_i B_i}.
$$

The EOS decision contributes NLL and has zero bytes. Runs with lossy held-out encoding have no BPB estimate. The GPT scores each real token exactly once, in overlapping causal contexts for long songs. Model A uses its own shorter context. Both therefore measure predictive coding at their configured context budgets. The table aggregates over bytes so longer songs carry more weight. A second question, performance on the average song, would need a macro-average.

The comparison resamples complete held-out songs with replacement. Each draw uses identical song indices in each condition and averages the per-song NLL differences over paired training seeds. The reported difference is the second condition minus the first, so negative values favor the second condition. Percentile intervals describe test-song sampling variability conditional on the observed seeds. Sample standard deviation across training seeds is a separate quantity. When each run uses a single seed, the table leaves its seed SD blank. The script omits paired contrasts for different seed sets, and records the sets in the per-run summaries. The intervals are descriptive without simultaneous multiple-comparison adjustment. If multiple members of a version group are retained in a future test corpus, resample entire groups or collapse them to one representative before inference.

## Generated continuations and style

The evaluator uses the same fixed neutral French prompt suite, sampling seeds, token cap, nucleus cutoff and temperature across systems. Its inputs exclude prompts from all continuation measurements. Equal token counts have different length implications for character and subword models. A common character cap limits contributions to style statistics, while originality checks always use the full continuation. Report observed output sizes, empty completions and the length imbalance with full reference songs. Reassess length-sensitive statistics on longer and length-matched samples before interpreting a ranking.

Character trigram and word unigram Jensen–Shannon divergences use empirical distributions and base-two logarithms, bounded by zero and one when both distributions have support. Terms are Unicode case-folded, and internal apostrophes and hyphens remain part of a word. TF–IDF uses target training documents for IDF and vocabulary in every model. Within-document term weights are (1+\log(tf)) multiplied by smoothed IDF. The evaluator computes the cosine between sums of unit-length document vectors. Terms absent from the fitted vocabulary contribute zero. A cosine of zero is returned for empty vectors.

The descriptive scores include type count, distinct unigram and bigram fractions, hapax type fraction, average line length, repeated lines, punctuation and newline rates, and the frequency of a small fixed slang lexicon and subject/disjunctive pronouns. These lexicons cover a subset of French usage. Orthographic rhyme counts adjacent nonempty lines with the same last two letters of the last word. A blank line breaks the sequence. Silent letters, identical words, homophones and internal rhymes limit its interpretation. Function-word counts are a surface syntax proxy. None of these diagnostics measures semantic coherence directly.

## Training overlap

For each continuation, a suffix automaton finds the exact longest contiguous character match and the longest normalized word match across training songs. A separate calculation measures the fraction of unique generated word five-grams present anywhere in a pool and the maximum whole-song word-trigram Jaccard score. Short samples with fewer than five words have an undefined five-gram fraction. Empty generations have no exact-continuation hit. Near-duplicate status uses a whole-song Jaccard threshold of 0.8. A short copied segment in a longer source can have a low whole-song score, which the substring measurement helps detect.

Check the target training pool for all conditions. A checkpoint exposed to the broad pool through training or tokenizer fitting also receives a separate audit against broad training. The pool can contain songs a finite training budget never sampled. A hit identifies possible corpus reproduction and requires interpretation. Common idioms, short matches and repeated choruses can arise without learned copying. The private screening rule flags a verbatim match of at least 80 characters, at least 12 consecutive normalized words, or a near-duplicate song. Reports contain aggregate counts. Local private records contain source IDs and offsets for contextual inspection. Generated passages remain private pending review.

## Reproducible commands

```bash
python scripts/train_baseline.py --data data/processed --out runs/A/model.json.gz
python scripts/evaluate.py --data data/processed --model baseline --checkpoint runs/A/model.json.gz --out runs/A/eval
python scripts/evaluate.py --data data/processed --model gpt --checkpoint runs/B/last.pt --tokenizer runs/tokenizers/byte_bpe.json --out runs/B/eval
python scripts/compare.py --run A=runs/A/eval --run B=runs/B/eval --run C=runs/C/eval --out results/comparison
```

Supply a frozen tokenizer path corresponding to each checkpoint. Repeat a label for another seed of that same condition. Cost fields distinguish the duration and tokens of the final stage from the complete sequence of updates used to produce the checkpoint when available. Run directories contain all private text. The comparison directory contains only aggregate statistics, training histories and figures.
