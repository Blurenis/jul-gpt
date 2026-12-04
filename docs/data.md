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

## Test sans télécharger le corpus

```bash
python -m tests.test_data_split
```
