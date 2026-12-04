# Blind review of synthetic French continuations

Recruit at least three fluent French speakers familiar with rap. Record the recruitment method, fluency, familiarity with French rap, conflicts of interest, and consent to anonymized aggregate reporting. Let participants withdraw. Give raters the same short rubric and a practice round on separate invented examples. Specify the prompts, decoding settings, eligible runs and packet randomization seed before examining the model identities.

```bash
python scripts/human_eval.py prepare --run A=runs/A/eval --run B=runs/B/eval --run C=runs/C/eval --raters 3 --out runs/blind/round1
python scripts/human_eval.py summarize --packet runs/blind/round1 --out results/human_round1.json
```

Choose unique condition labels for individual run/seed combinations. The coordinator keeps `private_key.csv` separate. Each rater receives only their shuffled CSV and instructions. The packet labels all continuations as synthetic and shows the neutral prompt separately. If a model produces an empty or overlap-flagged response, the corresponding prompt/decoding-seed block is omitted for every condition. Record the number of omitted blocks and the automated flag rates separately. The resulting human estimand is quality among complete, eligible blocks. Preserve the private key for recombining ratings after collection. Do not circulate text until the coordinator has privately checked it for problematic reproduction.

Read each continuation once in context and again aloud. Rate each dimension independently on a scale from one to five. Use two or four for judgments between the adjacent anchors. Leave a rating blank when you cannot assess it. Evaluate colloquial French, regional spelling and intentional ellipsis in context. Give no extra credit for recognizable artist quotations.

| Dimension | 1 | 3 | 5 |
|---|---|---|---|
| Coherence | Phrases have no discernible connection | A local idea is clear, with some abrupt turns | The continuation develops an intelligible idea from the prompt |
| Grammar | Word forms or order obscure most meaning | Several disruptions, with recoverable meaning | Syntax and colloquial usage support the intended meaning |
| French rap characteristics | Few credible features of French rap | Some plausible register or phrasing | Register, voice and line construction form a convincing whole |
| Rhythm | The text is difficult to phrase aloud | Some lines sustain a flow | Cadence, pauses and line transitions support a sustained performance |
| Perceived originality | Mostly generic or recognizable wording | A mix of familiar and fresh phrasing | Distinctive combinations and imagery throughout |
| Overall quality | Hard to use as an original rap passage | A partially successful draft | An effective, coherent passage on its own terms |

Raters work independently. Avoid discussion and model guesses until their sheets are frozen. The summary records category counts and median by condition and dimension. For agreement, it calculates quadratic-weighted Cohen’s kappa separately for each pair of raters using mutually scored items, with the overlap count. A missing kappa indicates no paired data or zero expected disagreement. Agreement can be sensitive to skewed ratings and the small number of items. Multiple ratings on the same passage share its prompt and text. Treat them as repeated measurements. Perceived originality is subjective and should be interpreted alongside corpus-overlap audits. Demographic familiarity, prompt selection and knowledge of the genre also shape the scores.
