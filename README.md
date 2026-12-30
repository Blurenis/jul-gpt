# Jul-GPT

Projet final du cours NLP (aivancity, PGE4) : générer du rap français à la manière de JuL avec un petit GPT entraîné depuis zéro.

**Question de recherche.** Pré-entraîner un GPT sur tout le rap francophone, puis l'affiner sur JuL, prédit-il mieux des chansons de JuL jamais vues qu'un GPT de même taille entraîné sur JuL seul ? On répond sur un test figé de 79 chansons, en bits par octet (BPB, plus bas = mieux).

**Réponse courte.** Oui pour la prédiction : le pré-entraînement sur le rap FR fait passer le GPT de 1,800 à 1,384 bit/octet (écart -0,416, IC 95 % [-0,464 ; -0,371]), et tous les GPT finaux battent le n-gramme (2,114). L'affinage sur JuL rapproche le style mais n'améliore pas la prédiction. Les textes générés restent cohérents sur une ligne, rarement au-delà.

## Données

- **Source** : [Genius Song Lyrics with language information, version 1](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information) (Kaggle, 3,26 Go, paroles collectées sur Genius jusqu'au 11/01/2023, licence indiquée « Unknown »). Empreinte SHA-256 de l'archive utilisée : `0aaf6297e66a1d2642a52f7e66c655fb203dec888c60625a1cc5b0b2d2326ffa`.
- **Corpus** : 111 915 chansons étiquetées `rap` et `fr`. Cible : 787 chansons dont JuL est l'artiste principal.
- **Split JuL** par groupes de versions proches (graine 42) : 629 entraînement, 79 validation, 79 test. Les 8 paires de chansons quasi identiques restent dans la même partie. Les chansons de validation et de test, et les textes d'autres artistes qui les recopient, sont retirés du corpus de pré-entraînement. Détails : [docs/data.md](docs/data.md), fichiers [data/splits/](data/splits/).
- **Nettoyage** : normalisation Unicode, sauts de ligne, accents, ponctuation et répétitions conservés (ils font le style). Pour le transfert, 1 288 textes de comptes éditoriaux « Genius … » (traductions de chansons étrangères) sont retirés du corpus large ([filter_editorial.py](scripts/filter_editorial.py)).
- **EDA** : [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) (entonnoir, longueurs, vocabulaire, mots fréquents, langues, doublons, valeurs manquantes) et [notebooks/01_eda_study.ipynb](notebooks/01_eda_study.ipynb) (audit des fichiers préparés et des splits).

Aucune parole, aucun poids, aucun tokenizer appris ni texte généré n'est dans le dépôt ([droits des données](reports/data_rights.md)). Le script de téléchargement récupère l'archive publique.

## Approches comparées

| Approche | Description | Rôle |
|---|---|---|
| n-gramme | Caractères, ordre 5, interpolation des contextes plus courts ([baseline.py](src/julgpt/baseline.py)) | Référence simple, imposée par la consigne |
| GPT JuL seul | Décodeur Transformer écrit de zéro ([model.py](src/julgpt/model.py)), BPE octet de 1 024 entrées appris sur JuL train, entraîné sur JuL seulement | Bras témoin |
| GPT rap FR seul | Même GPT entraîné environ un passage sur le rap FR, sans aucun jeton de JuL | Mesure ce qu'apporte le domaine seul |
| GPT rap FR puis JuL | Même GPT, rap FR puis affinage sur JuL | Modèle final |

Le modèle final « L » a 11 089 920 paramètres (6 blocs, 6 têtes, dimension 384, contexte 128). Architecture détaillée : [reports/architecture.md](reports/architecture.md). Protocole : [reports/protocol.md](reports/protocol.md).

## Résultats

### Test officiel, modèles finaux (79 chansons, une graine)

| Modèle | Bits/octet | IC 95 % (chansons) | Similarité TF-IDF au test | Suites signalées pour recopie | Entraînement (T4) |
|---|---:|---|---:|---:|---:|
| n-gramme | 2,114 | [2,066 ; 2,167] | 0,438 | 0 / 8 | 4 s (processeur) |
| GPT L, JuL seul | 1,800 | [1,745 ; 1,854] | 0,410 | 2 / 8 | 22 min |
| GPT L, rap FR seul | **1,353** | [1,308 ; 1,397] | 0,337 | 0 / 8 | 1 h 44 |
| **GPT L, rap FR puis JuL (final)** | 1,384 | [1,337 ; 1,429] | 0,392 | 0 / 8 | 1 h 46 |

| Contraste (second moins premier) | Écart en bits/octet | IC 95 % |
|---|---:|---|
| n-gramme → JuL seul | -0,314 | [-0,340 ; -0,290] |
| JuL seul → rap FR puis JuL | -0,416 | [-0,464 ; -0,371] |
| rap FR seul → rap FR puis JuL | +0,031 | [+0,023 ; +0,039] |

Intervalles : bootstrap apparié par chanson, 4 000 tirages. Rapport complet : [reports/test-transfer.md](reports/test-transfer.md), données : [reports/test-transfer/](reports/test-transfer/).

**Choix du modèle final.** « Rap FR puis JuL » prédit presque aussi bien que « rap FR seul », bat nettement JuL seul et le n-gramme, et c'est le seul des deux meilleurs qui a vu JuL : ses suites sont plus proches du style de JuL (TF-IDF 0,392 contre 0,337) et aucune n'est signalée pour recopie. Coût : environ 1 h 45 de GPU T4 gratuit pour le pré-entraînement, 11 M de paramètres (44 Mo en FP32) ; l'évaluation et la génération tournent sur processeur. Le n-gramme reste imbattable en coût (4 s) mais perd 0,73 bit/octet.

### Comment on en est arrivé là

1. **Pilote sur processeur** (petit GPT de 0,74 M de paramètres, 200 mises à jour par phase, 3 graines) : à budget égal, aucun gain du pré-entraînement (2,928 contre 2,906), et aucun GPT ne battait le n-gramme. [Rapport du pilote](reports/pilot/resultats.md).
2. **Diagnostic** : les courbes descendaient encore. Avec 5 000 mises à jour sur GPU, le même petit modèle gagne 0,49 bit/octet en validation : le pilote était sous-entraîné, et son pré-entraînement n'avait vu qu'environ 0,2 % du rap FR. [Taille et budget](reports/size-budget.md).
3. **Transfert sur GPU** avec un vrai passage sur le rap FR, réglé sur la validation seule : [reports/transfer.md](reports/transfer.md). Puis une seule lecture du test : tableau ci-dessus.

Les autres essais (fenêtres en début de chanson, fin de ligne, BPE 2 048, corpus marseillais, capacité) sont dans le [carnet des expériences](reports/experiments.md).

### Analyse d'erreurs, limites et biais

- **Cohérence** : les suites tiennent une ligne, puis dérivent ou bouclent sur les mêmes fragments. Un meilleur BPB ne suffit pas à obtenir des suites lisibles ([continuation.md](reports/continuation.md), [capacity.md](reports/capacity.md)).
- **Recopie** : le GPT JuL seul, qui a parcouru ses 0,9 M de jetons d'entraînement environ 19 fois, recopie des passages d'entraînement (2 suites sur 8 signalées). Le pré-entraînement supprime ce signal sur nos 8 suites.
- **Affinage trop fort** : le taux 3e-4 dégrade la prédiction dès 250 pas et fait oublier le rap FR. Il a été choisi sur la validation ; un taux plus faible reste à tester sur la validation.
- **Limites** : une seule graine pour les modèles finaux ; budgets de calcul différents entre les bras ; mesures de style sur 8 suites courtes ; pas encore d'évaluation humaine (protocole prêt : [human_evaluation.md](reports/human_evaluation.md)).
- **Biais** : étiquettes de genre et de langue venues de Genius sans annotation indépendante, transcriptions faites par la communauté Genius, corpus arrêté fin 2022 (les titres récents de JuL manquent), rap FR très dispersé (hors JuL, l'artiste le plus présent n'a que 322 titres sur 111 756). Le modèle imite un style ; il ne doit jamais être présenté comme une œuvre de JuL.

Métriques et méthode d'évaluation : [reports/evaluation.md](reports/evaluation.md).

## Installation

Python 3.11 ou 3.12 (testé avec Python 3.12.15 et PyTorch 2.14.1 sur processeur, PyTorch 2.14.1+cu130 sur GPU Colab). Les commandes utilisent un shell POSIX (Git Bash, WSL, Linux, macOS ou Colab).

```bash
git clone https://github.com/Blurenis/jul-gpt.git
cd jul-gpt
python -m pip install -r requirements.txt
python -m pytest -q            # tests sur données inventées, sans télécharger le corpus
```

## Reproduire

### 1. Données (environ 15 min)

```bash
python scripts/download_data.py --out data/raw/genius-song-lyrics.zip    # archive publique Kaggle, 3,3 Go
python scripts/prepare_data.py --input data/raw/genius-song-lyrics.zip --out data/processed

# Dossier d'entraînement sans le test
mkdir -p data/train-only
cp data/processed/{manifest.json,broad_train.jsonl,broad_val.jsonl,target_train.jsonl,target_val.jsonl} data/train-only/
python scripts/tokenizers_study.py --data data/train-only --kind char bpe byte_bpe --size 1024
```

### 2. Entraîner

Pilote sur processeur, 3 graines (graines fixées 11, 23, 37), environ 20 min d'entraînement et 10 min d'évaluation sur un portable à 4 threads :

```bash
python scripts/run_study.py --data data/train-only --config configs/pilot.yaml --device cpu --phase train
```

Modèles finaux sur GPU (environ 2 h 10 sur un T4, graine 11 ; conseils Colab : [docs/gpu-colab.md](docs/gpu-colab.md)) :

```bash
bash scripts/run_transfer.sh
```

### 3. Évaluer sur le test

```bash
python scripts/run_study.py --data data/processed --config configs/pilot.yaml --device cpu --phase evaluate   # pilote
bash scripts/run_test_eval.sh                                                                                # modèles finaux
```

Les graines du bootstrap (7123) et de la génération (101, 202) sont fixées dans les scripts.

**Reproduction vérifiée le 30/12/2026** sur une autre machine, depuis l'archive téléchargée : mêmes empreintes de données (`2b971ee3…`) et de tokenizer (`8e38da5c…`), n-gramme identique (2,114), GPT du pilote à 0,0011 bit/octet près au plus (PyTorch 2.14.1 au lieu de 2.6.0), contraste principal C moins B-matched de +0,022 [+0,020 ; +0,026]. Sous Windows, le fichier `.gitattributes` garde `data/splits/` en fins de ligne LF : sans lui, l'empreinte des données change. Les sorties détaillées, qui contiennent des textes générés, restent dans `runs/` et `results/`, ignorés par Git.

### 4. Notebooks

| Notebook | Contenu | Besoin |
|---|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Analyse exploratoire du corpus | `reports/corpus_eda.json` (dans le dépôt) |
| [01_eda_study](notebooks/01_eda_study.ipynb) | Fichiers préparés et étanchéité du split | étape 1 |
| [02_tokenization](notebooks/02_tokenization.ipynb) | Caractères, BPE et BPE octet comparés | étape 1 |
| [03_baseline](notebooks/03_baseline.ipynb) | Fonctionnement du n-gramme | étape 2 (pilote) |
| [04_gpt_from_scratch](notebooks/04_gpt_from_scratch.ipynb) | Masque causal, formes des tenseurs, gradient | rien |
| [05_pretraining_finetuning](notebooks/05_pretraining_finetuning.ipynb) | Budgets et courbes du transfert (pilote) | étape 2 (pilote) |
| [06_evaluation](notebooks/06_evaluation.ipynb) | Tableau du pilote et contrastes appariés | étape 3 (pilote) |

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Les notebooks n'affichent aucune parole : seulement des comptes, des scores et des figures.

### 5. Démo

```bash
python app/demo.py --runs runs/pilot --tokenizer runs/tokenizers/byte_bpe.json
```

Ouvrir http://127.0.0.1:8765, saisir une amorce inédite : la page montre, pour chaque modèle, les cinq prochains symboles les plus probables et une suite tirée au hasard. Mode d'emploi : [app/README.md](app/README.md).

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `src/julgpt/` | Préparation, tokenizers, n-gramme, GPT, entraînement, évaluation, audit de recopie |
| `scripts/` | Commandes de téléchargement, préparation, entraînement, évaluation, comparaison |
| `configs/` | Hyperparamètres de chaque expérience (YAML) |
| `data/splits/` | Affectations du split et exclusions, sans paroles |
| `notebooks/` | EDA et expériences, exécutés |
| `reports/` | Rapports, figures, tableaux de résultats |
| `app/` | Démo locale |
| `tests/` | Tests sur données inventées |
| `docs/` | Données, reproduction, Colab, organisation Git |

## Équipe

| Membre | Rôle |
|---|---|
| Léo Merville | Pipeline de données et split, EDA, n-gramme et GPT, pilote à budget égal, démo, essais de génération |
| Jérémie Ondzaghe | Étude taille et budget sur GPU, expérience de transfert, évaluation des modèles finaux sur le test |
| Prathmesh Singh Chouhan | Intégration finale du dépôt : notebooks exécutés, documentation du projet et portabilité des données sous Windows |

Organisation Git : [docs/workflow.md](docs/workflow.md). Soutenance : [reports/defense.md](reports/defense.md).

## Sources

- Jeu de données : Carlos G., [Genius Song Lyrics with language information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information), Kaggle.
- Bibliothèques : [PyTorch](https://pytorch.org/), [Hugging Face tokenizers](https://github.com/huggingface/tokenizers), NumPy, SciPy, Matplotlib, pandas, PyYAML.
- Modèle externe, studio facultatif de la démo seulement : [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Il n'entre dans aucune comparaison.
- Articles : Vaswani et al. 2017 (Transformer), Sennrich et al. 2016 (BPE), Chen et Goodman 1996 (lissage des n-grammes), Gururangan et al. 2020 (adaptation au domaine), Koehn 2004 (bootstrap apparié), Lee et al. 2022 et Carlini et al. 2021 (doublons et mémorisation), Hoffmann et al. 2022, Potash et al. 2015. Liste commentée : [reports/literature.md](reports/literature.md).

Le GPT, le n-gramme, la boucle d'entraînement et l'évaluation sont écrits pour ce projet ; aucun modèle pré-entraîné n'est utilisé dans les comparaisons.
