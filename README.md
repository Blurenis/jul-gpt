```text
     ██╗██╗   ██╗██╗             ██████╗ ██████╗ ████████╗
     ██║██║   ██║██║            ██╔════╝ ██╔══██╗╚══██╔══╝
     ██║██║   ██║██║     █████╗ ██║  ███╗██████╔╝   ██║
██   ██║██║   ██║██║     ╚════╝ ██║   ██║██╔═══╝    ██║
╚█████╔╝╚██████╔╝███████╗       ╚██████╔╝██║        ██║
 ╚════╝  ╚═════╝ ╚══════╝        ╚═════╝ ╚═╝        ╚═╝

    +------------------------------------------------+
    |  SIDE A : 98,472 French rap songs  (pre-train) |
    |  SIDE B : 629 JuL songs            (fine-tune) |
    |        .---.   ==================   .---.      |
    |       ( (o) )  |  11 M  weights |  ( (o) )     |
    |        '---'   ==================   '---'      |
    +--------\______________________________/--------+
```

<div align="center">

**A small GPT written from scratch that learns to rap in French, in the style of JuL**

Final project of the *NLP with Python* course taught by **Marion Schaeffer**<br/>
aivancity, PGE4, 2026-2027

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-orange)
![License](https://img.shields.io/badge/code-MIT-green)

[Results](#results) · [Data](#data) · [Model](#model) · [Install](#installation) · [Reproduce](#reproduce) · [Demo](#5-demo) · [Team](#team)

</div>

## The question

> Does a GPT pre-trained on French rap and then fine-tuned on JuL predict unseen JuL songs better than a GPT of the same size trained on JuL alone?

We answer on a frozen test set of 79 songs, in **bits per byte** (BPB): the average number of bits the model needs to encode one byte of lyrics. Lower is better.

**Short answer: yes.** Pre-training on French rap takes the GPT from 1.800 to 1.384 bits per byte (difference -0.416, 95% CI [-0.464, -0.371]), and every final GPT beats the n-gram baseline (2.114). Fine-tuning on JuL brings the style closer but does not improve prediction. Generated texts hold together for one line, rarely beyond.

```text
Bits per byte on the 79 test songs (shorter bar = better)

n-gram baseline         ██████████████████████████████████████████  2.114
GPT, JuL only           ████████████████████████████████████        1.800
GPT, French rap only    ███████████████████████████                 1.353
GPT, French rap -> JuL  ████████████████████████████                1.384  <- final model
```

## Project overview

```mermaid
flowchart LR
    A["Genius archive<br/>(Kaggle, 3.26 GB)"] --> B["Filter<br/>rap + French<br/>111,915 songs"]
    B --> C["Other artists<br/>deduplicated"]
    B --> D["JuL<br/>787 songs"]
    C --> E["Pre-training<br/>98,472 songs"]
    D --> F["Train<br/>629 songs"]
    D --> G["Validation<br/>79 songs"]
    D --> H["Test<br/>79 songs, frozen"]
    F --> T["Byte-level BPE<br/>1,024 tokens"]
    E --> M["GPT<br/>11 M parameters"]
    F --> M
    T --> M
    G -. "model selection" .-> M
    M --> R["Bits per byte,<br/>style, copy audit"]
    H --> R
```

## Data

- **Source**: [Genius Song Lyrics with language information, version 1](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information) (Kaggle, 3.26 GB, lyrics collected on Genius until 11 January 2023, licence listed as "Unknown"). SHA-256 of the archive we used: `0aaf6297e66a1d2642a52f7e66c655fb203dec888c60625a1cc5b0b2d2326ffa`.
- **Corpus**: 111,915 songs tagged `rap` and `fr`. Target: 787 songs with JuL as the main artist.
- **JuL split**, by groups of near-identical versions (seed 42): 629 train, 79 validation, 79 test. The 8 pairs of nearly identical songs stay in the same part. Validation and test songs, and texts by other artists that match them, are removed from the pre-training corpus. Details: [docs/data.md](docs/data.md), files: [data/splits/](data/splits/).
- **Cleaning**: Unicode normalization. Line breaks, accents, punctuation and repetitions are kept, because they carry the style. For the transfer experiment, 1,288 texts from "Genius ..." editorial accounts (translations of foreign songs) are removed from the broad corpus ([filter_editorial.py](scripts/filter_editorial.py)).
- **EDA**: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (funnel, lengths, vocabulary, frequent words, languages, duplicates, missing values) and [notebooks/01_eda_study.ipynb](notebooks/01_eda_study.ipynb) (audit of the prepared files and of the splits).

The repository contains no lyrics, no weights, no trained tokenizer and no generated text ([data rights](reports/data_rights.md)). The download script fetches the public archive.

## Approaches compared

```mermaid
flowchart LR
    J["JuL songs"] --> N["Character n-gram, order 5"] --> R0["<b>n-gram</b><br/>2.114"]
    W1["New GPT<br/>random weights"] --> A["Train on JuL"] --> R1["<b>JuL only</b><br/>1.800"]
    W2["New GPT<br/>random weights"] --> B["Pre-train on French rap"] --> R2["<b>French rap only</b><br/>1.353"]
    B --> C["Fine-tune on JuL"] --> R3["<b>French rap then JuL</b><br/>1.384, final model"]
```

Scores are test bits per byte.

| Approach | Description | Purpose |
|---|---|---|
| n-gram | Characters, order 5, interpolated with shorter contexts ([baseline.py](src/julgpt/baseline.py)) | Simple baseline, required by the assignment |
| GPT, JuL only | Transformer decoder written from scratch ([model.py](src/julgpt/model.py)), byte-level BPE with 1,024 entries learned on the JuL training songs, trained on JuL only | Control arm |
| GPT, French rap only | Same GPT trained for about one pass over French rap, without a single JuL token | Measures what the domain alone brings |
| GPT, French rap then JuL | Same GPT, French rap first, then fine-tuning on JuL | Final model |

Experimental protocol: [reports/protocol.md](reports/protocol.md).

## Model

The final model "L" has **11,089,920 parameters**: 6 blocks, 6 heads, width 384, context of 128 tokens. Attention, blocks, training loop and evaluation are written for this project with basic PyTorch layers.

```mermaid
flowchart TB
    I["Token IDs, up to 128"] --> E["Token embedding + position embedding<br/>width 384"]
    E --> L1
    subgraph BL["Decoder block, repeated 6 times"]
        direction TB
        L1["LayerNorm"] --> AT["Causal self-attention<br/>6 heads of 64"]
        AT --> P1(("+"))
        P1 --> L2["LayerNorm"] --> FF["Feed-forward<br/>384 to 1,536 to 384, GELU"]
        FF --> P2(("+"))
        P1 -- "residual" --> P2
    end
    E -- "residual" --> P1
    P2 --> LN["Final LayerNorm"]
    LN --> O["Projection to 1,024 tokens<br/>(weights shared with the embedding)"]
    O --> S["Softmax: probability of the next token"]
```

The causal mask is what makes it a language model: each token only sees itself and the tokens before it.

```text
             sees:  t1  t2  t3  t4
  token t1          ■   .   .   .
  token t2          ■   ■   .   .        ■ visible
  token t3          ■   ■   ■   .        . hidden (future)
  token t4          ■   ■   ■   ■
```

Shapes, formulas and training budgets: [reports/architecture.md](reports/architecture.md).

## Results

### Official test, final models (79 songs, one seed)

| Model | Bits/byte | 95% CI (songs) | TF-IDF similarity to test | Continuations flagged for copying | Training (T4) |
|---|---:|---|---:|---:|---:|
| n-gram | 2.114 | [2.066, 2.167] | 0.438 | 0 / 8 | 4 s (CPU) |
| GPT L, JuL only | 1.800 | [1.745, 1.854] | 0.410 | 2 / 8 | 22 min |
| GPT L, French rap only | **1.353** | [1.308, 1.397] | 0.337 | 0 / 8 | 1 h 44 |
| **GPT L, French rap then JuL (final)** | 1.384 | [1.337, 1.429] | 0.392 | 0 / 8 | 1 h 46 |

| Contrast (second minus first) | Difference in bits/byte | 95% CI |
|---|---:|---|
| n-gram → JuL only | -0.314 | [-0.340, -0.290] |
| JuL only → French rap then JuL | -0.416 | [-0.464, -0.371] |
| French rap only → French rap then JuL | +0.031 | [+0.023, +0.039] |

Intervals: paired bootstrap over songs, 4,000 draws. Full report: [reports/test-transfer.md](reports/test-transfer.md), data: [reports/test-transfer/](reports/test-transfer/).

**Choice of the final model.** "French rap then JuL" predicts almost as well as "French rap only" and clearly beats JuL only and the n-gram. Of the two best models, it is the only one that has seen JuL: its continuations are closer to JuL's style (TF-IDF 0.392 against 0.337) and none is flagged for copying. Cost: about 1 h 45 of free T4 GPU for pre-training and 11 M parameters (44 MB in FP32); evaluation and generation run on a CPU. The n-gram remains unbeatable on cost (4 s) but loses 0.73 bits per byte.

### Human evaluation (blind)

The continuations were rated blind by a human with the rubric of [human_evaluation.md](reports/human_evaluation.md) (1 to 5): shuffled sheet, no model names, 6 continuations per model with the same prompts and seeds for all. The 2 blocks where the JuL-only GPT copied its training songs are excluded for every model. First round: one rater from the team.

| Mean score (1 to 5) | n-gram | GPT L, JuL only | GPT L, final |
|---|---:|---:|---:|
| Coherence | 1.00 | 2.00 | 2.33 |
| Grammar | 1.00 | 2.67 | 3.00 |
| French rap characteristics | 1.83 | 3.33 | 2.83 |
| Rhythm | 1.17 | 3.17 | 3.17 |
| Perceived originality | 2.00 | 2.67 | 2.83 |
| Overall quality | 1.00 | 2.50 | 2.33 |

Both GPTs are far above the n-gram. The final model and the JuL-only GPT cannot be separated with 6 texts each, so the choice of the final model rests on the test set (-0.416 bits per byte) and on copying (0 / 8 against 2 / 8). Method, copy screen and limits: [reports/blind-rating.md](reports/blind-rating.md).

### How we got there

```mermaid
flowchart LR
    P["1. CPU pilot<br/>0.74 M parameters<br/>No gain, n-gram wins"] --> D["2. Diagnosis<br/>The pilot was<br/>under-trained"]
    D --> T["3. GPU transfer<br/>11 M parameters<br/>One pass over French rap"]
    T --> F["4. One reading<br/>of the test set<br/>-0.416 bits/byte"]
```

1. **CPU pilot** (small GPT with 0.74 M parameters, 200 updates per phase, 3 seeds): with equal budgets, no gain from pre-training (2.928 against 2.906), and no GPT beat the n-gram. [Pilot report](reports/pilot/resultats.md).
2. **Diagnosis**: the curves were still going down. With 5,000 updates on a GPU, the same small model gains 0.49 bits per byte on validation. The pilot was under-trained, and its pre-training had seen only about 0.2% of the French rap corpus. [Size and budget](reports/size-budget.md).
3. **GPU transfer** with a real pass over French rap, tuned on validation only: [reports/transfer.md](reports/transfer.md).
4. **A single reading of the test set**: the tables above.

The other experiments (windows at the start of songs, end of line, BPE 2,048, Marseille corpus, capacity) are in the [experiment log](reports/experiments.md).

### Why these metrics

The task is open-ended generation: a prompt has many good continuations and no single reference text. ROUGE, BLEU, chrF and BERTScore all score closeness to a reference, so here they would reward reproducing one particular song, which is the opposite of what we want. We therefore measure:

| What we want to know | Metric | Why |
|---|---|---|
| Does the model know how JuL writes? | Bits per byte on the 79 unseen test songs | Probability given to real held-out text. Dividing by bytes makes a character n-gram and a BPE model comparable, which perplexity per token does not |
| Is the difference real? | Paired bootstrap over songs, 95% CI | Every model is scored on the same songs, so differences are compared song by song |
| Does the generated text look like JuL? | TF-IDF similarity and word distribution distance to the test songs | Style proxy computed on generated continuations |
| Does it copy its training data? | Longest exact match and n-gram overlap with the training songs | A model that copies can score well on style while being useless |
| Is it repetitive? | Distinct unigrams and bigrams | Small models tend to loop |

Details and formulas: [reports/evaluation.md](reports/evaluation.md).

### Error analysis, limits and biases

Failures observed when reading the continuations (no generated text is published, see [data rights](reports/data_rights.md)):

| Failure | Model where it shows | Likely cause | Evidence |
|---|---|---|---|
| Invented words, fragments without stable words | Small GPTs, JuL-only GPT trained in small batches | Too little text: about 0.9 M JuL training tokens | [size-budget.md](reports/size-budget.md), [transfer.md](reports/transfer.md) |
| Loops on the same fragments, even after different prompts | Medium GPT, JuL-only GPT, final model (4 continuations out of 8, one line repeated up to six times in a row) | Context of 128 tokens, sampling at temperature 0.9 without a repetition penalty, too strong fine-tuning | [continuation.md](reports/continuation.md), [blind-rating.md](reports/blind-rating.md), distinct bigrams fall from 0.80 to 0.71 after fine-tuning |
| Grammar breaks: wrong verb forms, missing words, agreement errors | Final model (at least one line in each of its 8 continuations) | Small model, about 0.9 M JuL training tokens, colloquial spelling in the corpus | [blind-rating.md](reports/blind-rating.md): grammar 3.00 / 5 |
| Passages copied from training songs | JuL-only GPT (2 continuations out of 8 flagged) | It went through its training songs about 19 times | [test-transfer.md](reports/test-transfer.md) |
| Correct French but generic rap, little JuL in it | French rap only | It never saw JuL | TF-IDF similarity 0.337 against 0.392 for the final model |
| No coherence beyond one or two lines | Every GPT | Small model, short context, prediction objective that rewards local plausibility | [continuation.md](reports/continuation.md): 0 readable continuations out of 12 for the pilot models; final model: coherence 2.33 / 5 ([blind-rating.md](reports/blind-rating.md)) |

- **Fine-tuning too strong**: the 3e-4 learning rate degrades validation prediction after 250 steps and makes the model forget French rap. A lower rate remains to be tested on validation.
- **Limits**: a single seed for the final models; different compute budgets between arms; style measured on 8 short continuations; the human evaluation has a single rater from the team so far, so no agreement between raters yet (protocol: [human_evaluation.md](reports/human_evaluation.md), results: [blind-rating.md](reports/blind-rating.md)).
- **Biases**: genre and language tags come from Genius without independent annotation, transcriptions are made by the Genius community, the corpus stops at the end of 2022 (JuL's recent songs are missing), and French rap is very spread out (apart from JuL, the most represented artist has only 322 songs out of 111,756). The model imitates a style; its output must never be presented as a work by JuL.


## Installation

Python 3.12 (tested with Python 3.12.15 and PyTorch 2.14.1 on CPU, and PyTorch 2.14.1+cu130 on a Colab GPU). `requirements.txt` pins the exact versions used for the reported results. Commands use a POSIX shell (Git Bash, WSL, Linux, macOS or Colab).

```bash
git clone https://github.com/Blurenis/jul-gpt.git
cd jul-gpt
python -m pip install -r requirements.txt
python -m pytest -q            # tests on made-up data, no corpus download needed
```

## Reproduce

```text
 download ──> prepare ──> tokenizer ──> train ──> evaluate ──> demo
  3.3 GB      splits      BPE 1,024     CPU/GPU    79 songs     local
```

### 1. Data (about 15 min)

```bash
python scripts/download_data.py --out data/raw/genius-song-lyrics.zip    # public Kaggle archive, 3.3 GB
python scripts/prepare_data.py --input data/raw/genius-song-lyrics.zip --out data/processed

# Training folder without the test set
mkdir -p data/train-only
cp data/processed/{manifest.json,broad_train.jsonl,broad_val.jsonl,target_train.jsonl,target_val.jsonl} data/train-only/
python scripts/tokenizers_study.py --data data/train-only --kind char bpe byte_bpe --size 1024
```

### 2. Train

CPU pilot, 3 fixed seeds (11, 23, 37), about 20 min of training and 10 min of evaluation on a 4-thread laptop:

```bash
python scripts/run_study.py --data data/train-only --config configs/pilot.yaml --device cpu --phase train
```

Final models on a GPU (about 2 h 10 on a T4, seed 11; Colab advice: [docs/gpu-colab.md](docs/gpu-colab.md)):

```bash
bash scripts/run_transfer.sh
```

### 3. Evaluate on the test set

```bash
python scripts/run_study.py --data data/processed --config configs/pilot.yaml --device cpu --phase evaluate   # pilot
bash scripts/run_test_eval.sh                                                                                # final models
```

The bootstrap seed (7123) and the generation seeds (101, 202) are fixed in the scripts.

**Reproduction checked on 30 December 2026** on another machine, starting from the downloaded archive: same data fingerprint (`2b971ee3...`) and tokenizer fingerprint (`8e38da5c...`), identical n-gram score (2.114), pilot GPTs within 0.0011 bits per byte (PyTorch 2.14.1 instead of 2.6.0), main contrast C minus B-matched of +0.022 [+0.020, +0.026]. On Windows, the `.gitattributes` file keeps `data/splits/` with LF line endings: without it, the data fingerprint changes. Detailed outputs contain generated texts, so they stay in `runs/` and `results/`, which Git ignores.

### 4. Notebooks

| Notebook | Content | Needs |
|---|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Exploratory analysis of the corpus, with charts | `reports/corpus_eda.json` (in the repository) |
| [01_eda_study](notebooks/01_eda_study.ipynb) | Prepared files and leakage check of the split | step 1 |
| [02_tokenization](notebooks/02_tokenization.ipynb) | Characters, BPE and byte-level BPE compared | step 1 |
| [03_baseline](notebooks/03_baseline.ipynb) | How the n-gram works | step 2 (pilot) |
| [04_gpt_from_scratch](notebooks/04_gpt_from_scratch.ipynb) | Causal mask, tensor shapes, gradient | nothing |
| [05_pretraining_finetuning](notebooks/05_pretraining_finetuning.ipynb) | Learning curves of the final models, then the pilot budgets | nothing for the final models, step 2 for the pilot |
| [06_evaluation](notebooks/06_evaluation.ipynb) | Final test table, paired contrasts and metric choice, then the pilot | nothing for the final models, step 3 for the pilot |

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

The notebooks display no lyrics: only counts, scores and figures.

### 5. Demo

```bash
python app/demo.py --runs runs/pilot --tokenizer runs/tokenizers/byte_bpe.json
```

Open http://127.0.0.1:8765 and type a prompt of your own. For each pilot model, the page shows the five most likely next symbols and one randomly sampled continuation. User guide: [app/README.md](app/README.md).

```mermaid
flowchart LR
    U["Your prompt"] --> W["Local page<br/>127.0.0.1:8765"]
    W --> N["n-gram"]
    W --> G["Pilot GPTs"]
    N --> K["Top 5 next symbols<br/>+ one continuation<br/>per model"]
    G --> K
```

## Repository layout

```text
jul-gpt/
├── src/julgpt/      preparation, tokenizers, n-gram, GPT, training, evaluation, copy audit
├── scripts/         download, preparation, training, evaluation and comparison commands
├── configs/         hyperparameters of each experiment (YAML)
├── data/splits/     split assignments and exclusions, without lyrics
├── notebooks/       EDA and experiments, executed
├── reports/         reports, figures, result tables
├── app/             local demo
├── tests/           tests on made-up data
└── docs/            data, reproduction, Colab, Git workflow
```

Several detailed reports in `docs/` and `reports/` are written in French.

## Team

| Member | Role |
|---|---|
| Léo Merville | Data pipeline and split, EDA, n-gram and GPT, equal-budget pilot, demo, generation experiments |
| Jérémie Ondzaghe | Size and budget study on GPU, transfer experiment, evaluation of the final models on the test set |
| Prathmesh Singh Chouhan | Final integration of the repository: executed notebooks, project documentation and data portability on Windows |

Course instructor: **Marion Schaeffer**, aivancity.

Git workflow: [docs/workflow.md](docs/workflow.md). Questions to prepare for the oral defense: [reports/defense.md](reports/defense.md).

## Sources

- Dataset: Carlos G., [Genius Song Lyrics with language information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information), Kaggle.
- Libraries: [PyTorch](https://pytorch.org/), [Hugging Face tokenizers](https://github.com/huggingface/tokenizers), NumPy, SciPy, Matplotlib, pandas, PyYAML.
- External model, only for the optional studio of the demo: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It is not part of any comparison.
- Papers: Vaswani et al. 2017 (Transformer), Sennrich et al. 2016 (BPE), Chen and Goodman 1996 (n-gram smoothing), Gururangan et al. 2020 (domain adaptation), Koehn 2004 (paired bootstrap), Lee et al. 2022 and Carlini et al. 2021 (duplicates and memorization), Hoffmann et al. 2022, Potash et al. 2015. Annotated list: [reports/literature.md](reports/literature.md).

The GPT, the n-gram, the training loop and the evaluation are written for this project; no pre-trained model is used in the comparisons.
