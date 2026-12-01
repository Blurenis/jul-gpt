# jul-gpt

Testing different approaches to find which one works best at generating French rap lyrics in the style of Jul: n-gram baseline, GPT trained from scratch, pre-trained GPT fine-tuned.

NLP final project, aivancity PGE4 (2026-2027).

## Problem statement

Can a small language model imitate the style of a single French rapper?
Research question: **does pre-training on the whole French rap corpus improve the imitation of one artist, compared with training on that artist alone?**

## Dataset

- Source: [Genius Song Lyrics with language information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information) (Kaggle).
- We keep French rap songs (`tag == "rap"`, `language == "fr"`), then the songs of the target artist.
- Lyrics are copyrighted: they are **never committed** to this repository. Run the download script instead (see below).

## Approaches compared

All approaches are evaluated on the same held-out songs.

| # | Approach | Training data |
|---|---|---|
| 1 | Character n-gram language model (baseline) | Target artist |
| 2 | GPT trained from scratch | Target artist only |
| 3 | GPT trained from scratch, then fine-tuned | All French rap, then target artist |
| 4 | Pre-trained GPT fine-tuned (optional) | Target artist |

## Evaluation

- Perplexity (bits per character) on unseen songs
- Style imitation: score given by an artist classifier to the generated lyrics
- Rhyme density and lexical diversity (distinct-n), compared with the real lyrics
- Memorisation: share of generated lines copied verbatim from the training set
- Blind human test: real vs generated verses
- Limits and biases: offensive language, repetition, copyright

## Results

To be completed.

## Repository structure

```
data/        download and filtering script (no lyrics committed)
notebooks/   EDA and experiments, executed with outputs
src/         preprocessing, models, training, evaluation
app/         demo
reports/     figures, results tables, slides (PDF)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Kaggle credentials are needed to download the data: copy `.env.example` to `.env` and fill it, or place `kaggle.json` in `~/.kaggle/`.

## Usage

```bash
python data/download.py       # download the dataset and keep French rap
```

Training, evaluation and demo commands: to be completed.

## Team

| Member | Role |
|---|---|
| Jérémie Ondzaghe | To be defined |
| Léo Merville | To be defined |
| Chouhan | To be defined |

## Sources and credits

- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and the video "Let's build GPT: from scratch, in code, spelled out". Any code reused from these sources is marked in the code.
- Malmi et al., *DopeLearning: A Computational Approach to Rap Lyrics Generation*, KDD 2016 (rhyme density).
- Genius Song Lyrics dataset, Kaggle (link above).
