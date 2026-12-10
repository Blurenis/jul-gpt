# Taille et budget d'entraînement sur JuL seul (GPU)

Le pilote officiel a tourné sur CPU avec 200 mises à jour par phase, et le test
de [capacité](capacity.md) avec 800. Les courbes de ces essais descendaient
encore à la dernière évaluation : on ne savait pas si les GPT étaient limités
par leur taille ou simplement pas assez entraînés. Cette étude répond à cette
seule question, sur la validation, sans toucher au test officiel ni à la démo.

## Protocole

- Mêmes données que le pilote : archive Kaggle d'empreinte `0aaf6297…`,
  manifeste d'empreinte `2b971ee3…`, 629 titres JuL en entraînement, 79 en
  validation. Le test est absent du dossier d'entraînement (`data/train-only`).
- BPE octet de 1 024 entrées appris sur JuL train (`tokenizer_sha256`
  `8e38da5c…`).
- Phase `artist` seule : initialisation aléatoire, JuL uniquement, aucun
  pré-entraînement sur le rap FR.
- 5 000 mises à jour de 8 × 128 positions, soit environ 5,1 M de jetons vus,
  c'est-à-dire environ 5,7 passages sur JuL train (estimation à partir du ratio
  jetons par titre de la validation). Cosinus de 3e-4 vers 3e-5, 100 pas de
  chauffe, dropout 0,1, précision mixte, graine 11.
- Une évaluation sur les 79 titres de validation toutes les 250 mises à jour.
- Trois tailles, seules la largeur et la profondeur changent (contexte 128) :

| Modèle | d_model | Têtes | Blocs | Paramètres | Configuration |
|---|---:|---:|---:|---:|---|
| S | 128 | 4 | 3 | 742 528 | [jul-S.yaml](../configs/jul-S.yaml) |
| M | 256 | 4 | 4 | 3 454 464 | [jul-M.yaml](../configs/jul-M.yaml) |
| L | 384 | 6 | 6 | 11 089 920 | [jul-L.yaml](../configs/jul-L.yaml) |

S et M ont exactement les architectures du [test de capacité](capacity.md) :
seul le budget change.

## Résultats (une graine, validation)

| Modèle | Bits/octet validation à 5 000 pas | Même architecture à 800 pas (CPU) | Écart validation moins entraînement | Durée T4 |
|---|---:|---:|---:|---:|
| S | **2,206** | 2,691 | environ 0,005 | 116 s |
| M | **1,950** | 2,507 | environ 0,07 | 144 s |
| L | **1,789** | non mesuré | environ 0,18 et en hausse | 280 s |

Référence : le n-gramme d'ordre 5 du pilote obtient 2,114 bits/octet, mais sur
le test officiel ; la comparaison avec nos chiffres de validation est donc
indicative.

![Courbes de validation, entraînement contre validation, écart](figures/size-budget.png)

Les valeurs pas à pas sont dans [size-budget.json](size-budget.json).

## Lecture

1. **Le pilote était surtout sous-entraîné.** À architecture identique, passer
   de 800 à 5 000 mises à jour fait gagner 0,49 bit/octet à S et 0,56 à M.
   C'est plus que l'écart entre les bras du pilote.
2. **Plus grand est meilleur à chaque évaluation.** L est devant M et M devant
   S du premier au dernier point. L passe sous la ligne du n-gramme vers 1 700
   pas, M vers 2 500 ; S ne la franchit pas.
3. **Les trois courbes descendent encore à 5 000 pas**, alors que le taux
   d'apprentissage est déjà au plancher du cosinus. Le meilleur point de
   validation est le dernier pour les trois modèles.
4. **L commence à apprendre par cœur.** Son écart entre validation et
   entraînement grimpe à 0,18 bit/octet et continue de monter ; M reste vers
   0,07, S n'en a presque pas. Avec environ 0,9 M de jetons d'entraînement
   pour 11 M de paramètres, c'est attendu : JuL seul ne suffit plus à nourrir
   L, ce qui donne une raison concrète de tester le pré-entraînement.
5. **Ordre de grandeur pour un entraînement plus long** (extrapolation à la
   main, peu fiable car le cosinus et le sur-apprentissage déforment la fin des
   courbes) : L autour de 1,65 à 1,72, M autour de 1,80 à 1,85, S autour de
   2,10 à 2,15 bits/octet.

Lecture qualitative des suites, faite par un seul lecteur et sans citation
(aucun texte généré n'est publié, voir [droits des données](data_rights.md)) :
S produit des fragments sans mots stables, M des mots corrects mais des boucles
répétitives, L un registre proche de JuL sans cohérence d'une ligne à l'autre.

## Limites

- Une seule graine : les écarts de quelques centièmes ne sont pas établis.
- Validation uniquement ; aucune décision n'a été prise sur le test officiel.
- Le cosinus fixé à 5 000 pas impose la forme de la fin de courbe ; un budget
  plus long doit être relancé avec son propre calendrier.
- La perte d'entraînement est convertie en bits/octet avec le ratio
  octets/jeton de la validation (2,44) : la courbe d'entraînement est une
  approximation.
- Les durées dépendent de la machine Colab attribuée.

## Points relevés pour la suite

- **Couverture du pré-entraînement du pilote.** 200 mises à jour de 8 × 128
  positions représentent environ 0,2 % des jetons de `broad_train`
  (99 760 titres ; ordre de grandeur). Le bras « rap FR puis JuL » du pilote
  n'a donc vu qu'une infime partie du rap FR ; son résultat ne dit pas encore
  ce que vaut un vrai pré-entraînement.
- **Traductions dans le corpus large.** 1 356 textes du compte « Genius
  traductions françaises » sont des traductions de chansons étrangères. Il
  faudrait vérifier s'ils entrent dans `broad_train` et, si oui, les exclure.
- **Date du corpus.** L'archive Kaggle date du 11/01/2023 : les sorties de
  JuL après fin 2022 sont absentes (787 titres retenus contre au moins 850
  titres en artiste principal selon MusicBrainz).

## Prochaines expériences proposées

1. L pendant 15 000 pas (même recette, cosinus recalé) pour mesurer où la
   validation remonte.
2. L pré-entraîné sur le rap FR avec au moins un passage complet sur
   `broad_train` (lots plus grands sur GPU), puis affiné sur JuL, à comparer
   au point 1 à budget de calcul égal.
3. BPE 2 048 et 4 096 sur L.
4. Affinage d'un GPT-2 français existant, par exemple
   [asi/gpt-fr-cased-small](https://huggingface.co/asi/gpt-fr-cased-small)
   (124 M de paramètres, Apache 2.0), comme borne haute.

## Reproduire

Préparer `data/train-only` et le tokenizer comme dans
[la procédure](../docs/reproduce.md), puis sur GPU :

```bash
for size in S M L; do
  python scripts/train_gpt.py --stage artist --data data/train-only \
    --tokenizer runs/tokenizers/byte_bpe.json --config configs/jul-$size.yaml \
    --seed 11 --device cuda --out runs/budget/artist-$size
done
```

Chaque dossier contient `history.jsonl` ; les bits/octet de validation
s'obtiennent par `val_loss × 113 458 / 276 304 / ln 2` (jetons et octets de la
validation). Les poids restent dans `runs/`, ignoré par Git.

## Références

- Chinchilla, environ 20 jetons par paramètre à calcul optimal :
  [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)
- Répéter les données jusqu'à environ 4 passages coûte peu :
  [Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)
- Génération de rap à la manière d'un artiste, mesure de similarité au corpus :
  [Potash et al., 2015 (GhostWriter)](https://aclanthology.org/D15-1221/)
- Rimes et rythme dans un modèle de rap :
  [Xue et al., 2021 (DeepRapper)](https://arxiv.org/abs/2107.01875)
