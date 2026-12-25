#!/usr/bin/env bash
# Rap FR puis JuL contre JuL seul, modèle L, une graine. Voir reports/transfer.md.
# Prérequis : data/train-only et runs/tokenizers/byte_bpe.json (docs/reproduce.md), un GPU.
set -euo pipefail

T=runs/transfer
D=data/transfer
TOK=runs/tokenizers/byte_bpe.json
CFG=configs/jul-L-transfer.yaml
SEED=${SEED:-11}

python scripts/filter_editorial.py --src data/train-only --dst $D

# A : JuL seul, gros lots, arrêt sur la validation, puis affinage en petits lots
python scripts/train_gpt.py --stage matched --data $D --tokenizer $TOK --config $CFG \
  --seed $SEED --device cuda --out $T/A-matched
python scripts/train_gpt.py --stage finetune --data $D --tokenizer $TOK --config $CFG \
  --seed $SEED --device cuda --init $T/A-matched/best.pt --out $T/A-finetune

# B : environ un passage sur le rap FR, puis affinage sur JuL
python scripts/train_gpt.py --stage pretrain --data $D --tokenizer $TOK --config $CFG \
  --seed $SEED --device cuda --out $T/B-pretrain
python scripts/train_gpt.py --stage finetune --data $D --tokenizer $TOK --config $CFG \
  --seed $SEED --device cuda --init $T/B-pretrain/best.pt --out $T/B-finetune
