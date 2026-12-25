#!/usr/bin/env bash
# Évaluation sur le test officiel du n-gramme et des modèles L du transfert.
# Prérequis : data/processed (prepare_data.py), runs/tokenizers/byte_bpe.json et
# les checkpoints runs/transfer/<bras>/best.pt produits par scripts/run_transfer.sh.
set -euo pipefail
D=data/processed
TOK=runs/tokenizers/byte_bpe.json
DEVICE=${DEVICE:-cuda}

python scripts/train_baseline.py --data "$D" --out runs/A/model.json.gz --order 5 --strength 5
python scripts/evaluate.py --data "$D" --model baseline --checkpoint runs/A/model.json.gz \
  --out runs/A/eval --max-new-tokens 160

for ARM in A-finetune A-matched B-pretrain B-finetune; do
  python scripts/evaluate.py --data "$D" --model gpt --checkpoint "runs/transfer/$ARM/best.pt" \
    --tokenizer "$TOK" --device "$DEVICE" --out "runs/transfer/$ARM/eval" --max-new-tokens 160
done

python scripts/compare.py \
  --run ngram=runs/A/eval \
  --run jul_seul=runs/transfer/A-finetune/eval \
  --run jul_seul_gros_lots=runs/transfer/A-matched/eval \
  --run rapfr_sans_jul=runs/transfer/B-pretrain/eval \
  --run rapfr_puis_jul=runs/transfer/B-finetune/eval \
  --out runs/compare_test
