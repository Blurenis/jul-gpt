# Jul-GPT : préparation du split

Source : [Genius Song Lyrics, version 1 (Kaggle)](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information).
Empreinte SHA-256 de l’archive analysée : `0aaf6297e66a1d2642a52f7e66c655fb203dec888c60625a1cc5b0b2d2326ffa`.

## Reproduire

Dans un environnement Python 3.11 ou 3.12 :

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw data/processed
python scripts/extract_french_rap.py data/raw/genius-song-lyrics.zip data/processed/fr_rap.private.jsonl
python scripts/build_jul_split.py data/processed/fr_rap.private.jsonl data/splits
```

Ne pas publier l’archive, ni le fichier temporaire, ni des paroles. Les CSV fournis ne contiennent que des identifiants, des affectations ou des scores. Le nettoyage employé pour comparer les textes ne doit pas être repris tel quel pour l'entraînement : conservez les sauts de ligne et les répétitions pertinentes dans le texte d'entraînement.

## Utiliser les fichiers

- `jul_split.csv` : affectation des chansons créditées à JuL comme artiste principal. Les variantes détectées restent ensemble. Entraîner le GPT JuL-seul sur `train` ; régler les paramètres sur `validation` ; utiliser `test` seulement pour l’évaluation finale.
- `pretrain_exclusions.csv` : retirer ces identifiants du corpus français de pré-entraînement avant de former les séquences. Inclut les chansons de validation/test et les entrées externes qui leur correspondent selon la détection.
- `similarity_matches.csv` : paires signalées, à vérifier qualitativement par échantillonnage. Les paires ne sont pas une annotation humaine.
- `summary.json` : métriques et paramètres.

## Méthode

On ne conserve que les paroles non vides dont les métadonnées indiquent `language=fr` et `tag=rap`. On détecte les textes exacts après normalisation Unicode et tokenisation, puis les versions proches d'un titre de JuL avec des ensembles de suites de cinq mots. Seuil : Jaccard >= 0,65 ; ou inclusion >= 0,88 si le plus petit ensemble fait au moins la moitié du plus grand ; au moins 25 suites communes pour les rapprochements non exacts. La graine du split par groupes est 42.

Le score est une heuristique : il ne couvre pas toutes les variantes, et ne recherche pas de chaînes de correspondance uniquement entre titres d’autres artistes. Les erreurs des étiquettes de langue/genre et les collaborations présentes uniquement dans le champ invité ne sont pas corrigées. Relire un échantillon de correspondances et de cas limites avant de lancer les entraînements finaux.

## Brancher le pipeline Study sur le split commun

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py --input data/raw/genius-song-lyrics.zip --out data/processed
```

Le script accepte aussi le CSV extrait. Il ne recalcule pas les groupes ni les affectations JuL : tous les IDs publiés sont conservés avec le nettoyage commun, y compris les variantes appartenant au même groupe. Le n-gramme et les GPT de Study se servent alors des mêmes `target_train`, `target_val` et `target_test`. Le corpus large de Study est volontairement distinct : il exclut tous les titres JuL, les correspondances externes signalées et les copies textuelles exactes des chansons JuL après normalisation. Il déduplique aussi les textes exacts entre titres non-JuL avant de réserver environ 10 % des groupes au contrôle large. Il ne garantit pas la détection exhaustive des reprises ou variantes proches entre titres non-JuL.

La nouvelle empreinte lie les manifestes et les fichiers produits. Refaire le tokenizer, les entraînements et les évaluations : les anciens résultats ne sont pas directement comparables. `--experimental-resplit` conserve l’ancien comportement pour les fixtures ; ne pas l’utiliser sur l’expérience principale. Les JSONL, tokenizers et checkpoints restent locaux.

## Test sans télécharger le corpus

```bash
python -m tests.test_data_split
```

## Reproduire l’EDA

Depuis la racine du dépôt, après avoir téléchargé l’archive Kaggle version 1 :

```bash
python -m pip install -r requirements-eda.txt
python scripts/summarize_corpus.py data/raw/genius-song-lyrics.zip
python scripts/run_eda_notebook.py
python -m unittest tests.test_text tests.test_eda tests.test_dataset
```

Le rapport source est `reports/corpus_eda.json`. Le notebook contient ses sorties exécutées.
Les statistiques textuelles excluent les chansons JuL de validation/test et les exclusions
supplémentaires du corpus d'apprentissage. Le nettoyage commun des futurs modèles est
`src/jul_gpt/data/text.py`. Il conserve les répétitions, accents, ponctuation et
structure de lignes ; les empreintes servant à repérer les versions proches ont leur
propre normalisation, qui n’est pas donnée aux modèles.

### Points à retenir de l'EDA

- JuL (apprentissage) : longueur médiane de 521 tokens lexicaux, p90 de 963,
  vocabulaire observé de 23 256 tokens lexicaux. Le pilote a ensuite appris un BPE octets de taille 1 024, exclusivement sur ce split.
- Le texte de 8 paires de chansons de JuL justifie de traiter ces paires
  comme des groupes pour le split. Deux entrées créditées à d'autres artistes ont
  également été signalées ; l'une est liée à une chanson tenue à l'écart et a été
  exclue du pré-entraînement. Le score de titre n’est pas un critère d’inclusion :
  des titres différents peuvent avoir beaucoup de paroles en commun. Nous conservons
  donc les groupes par prudence, sans les déclarer copies certaines.
- Sur le filtre `rap` / `fr`, les deux champs de détection de langue sont
  d’accord sur le français. Ce constat est conditionnel au filtre et ne mesure
  pas la précision linguistique du corpus complet.
- Point de raccord pour le n-gramme et le GPT : `iter_documents` dans
  `src/jul_gpt/data/dataset.py`, qui applique les exclusions et fournit
  les chansons séparément, sans former de fenêtres entre deux titres.
