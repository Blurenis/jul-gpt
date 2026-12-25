# Reproduire l’étude et la démo

Le pilote chiffré a été exécuté sur CPU, Python 3.12.16 et PyTorch 2.6.0+cpu. Détails et empreintes : [rapport](../reports/pilot/resultats.md). Pour obtenir les mêmes données, partir de la version Kaggle et de l’empreinte précisées dans [Données](data.md).

Ces commandes utilisent Python 3.11 ou 3.12 et un shell POSIX (par exemple Git Bash ou WSL sur Windows). Placer d’abord l’archive dans `data/raw/genius-song-lyrics.zip`.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py --input data/raw/genius-song-lyrics.zip --out data/processed

# Le test n’est pas présent dans le répertoire d’entraînement.
mkdir -p data/train-only
cp data/processed/{manifest.json,broad_train.jsonl,broad_val.jsonl,target_train.jsonl,target_val.jsonl} data/train-only/

python scripts/tokenizers_study.py --data data/train-only --kind byte_bpe --size 1024
python scripts/run_study.py --data data/train-only --config configs/pilot.yaml --device cpu --phase train
python app/demo.py --runs runs/pilot --tokenizer runs/tokenizers/byte_bpe.json
```

Ouvrir http://127.0.0.1:8765 pour la démo. L’[option studio externe](../app/README.md#studio-guidé-facultatif) est indépendante. Pour réduire le temps d’un essai de démo, passer `--seeds 11 --skip-half` à l’entraînement, mais ce n’est plus la reproduction complète.

Une fois le protocole et les hyperparamètres figés, l’évaluation officielle est une commande séparée. Ne pas l’utiliser pour explorer les variantes :

```bash
python scripts/run_study.py --data data/processed --config configs/pilot.yaml --device cpu --phase evaluate
python -m pytest -q
```

Les courbes d’entraînement et un explorateur hors ligne se trouvent dans [reports/pilot](../reports/pilot/). L’étape de validation et les essais de continuation sont documentés [séparément](../reports/continuation.md).
