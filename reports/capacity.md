# Comparaison de capacité sur JuL seul

Le preset de capacité standard modifie aussi la longueur du contexte et le budget.
Ici, seules la largeur et la profondeur augmentent (128 → 256 et 3 → 4 blocs,
4 têtes dans les deux cas). On garde 128 positions de contexte, le BPE de 1 024
entrées appris sur JuL train, une initialisation aléatoire avec la même graine,
600 mises à jour puis 200 avec remise à zéro de l’optimiseur, et 819 200 positions
supervisées pour chacun. Les deux phases ne lisent que JuL train/validation ;
la variante Marseille sert seulement à réutiliser exactement le même manifeste
que le témoin du [pilote précédent](marseille.md).

## Reproduire

Préparer les variantes et le pilote court suivant [la procédure régionale](marseille.md).
Utiliser des dossiers locaux ne contenant pas le test.

```bash
data=runs/marseille-variants/marseille
python scripts/train_gpt.py --stage matched --data "$data" --tokenizer "$data/tokenizer.json" --config configs/jul-capacity.yaml --seed 11 --device cpu --out runs/capacity/matched
python scripts/train_gpt.py --stage finetune --data "$data" --tokenizer "$data/tokenizer.json" --config configs/jul-capacity.yaml --seed 11 --device cpu --init runs/capacity/matched/last.pt --out runs/capacity/finetune
python scripts/compare_jul_capacity.py --data "$data" --pilot runs/marseille-pilot --large-checkpoint runs/capacity/finetune/last.pt --out runs/capacity/evaluation
```

Le script compare les bits par octet sur les 79 titres de validation, audite les
24 suites par modèle sur JuL train et produit une lecture anonymisée. Les amorces
et graines de génération sont celles du pilote ; seules les données agrégées
sont publiées. Les comparaisons de durée CPU restent indicatives et dépendent
des conditions de la machine.

## Résultat (une graine d’entraînement)

| GPT JuL-seul | Bits/octet sur validation (moins = mieux) | Suites lisibles et dans le sujet | Durée CPU du parcours |
|---|---:|---:|---:|
| 742 528 paramètres | 2,691 | 0/24 | 50,7 s |
| 3 454 464 paramètres | 2,507 | 0/24 | 160,5 s |

Le plus grand GPT gagne 0,184 bit/octet mais les deux échouent à produire des
suites lisibles et liées à l’amorce. On retrouve les fragments répétés et les
ruptures syntaxiques. Le plus grand GPT a demandé environ 3,2 fois plus de temps
CPU d’entraînement à nombre de positions identique. Les mesures d’inférence pure
sur la machine de test ont été d’environ 48 ms et 126 ms par suite, sans serveur.
Ces mesures sont indicatives, pas un benchmark de latence en production.

Les 48 suites ont été examinées une fois par l’assistant avec identités masquées,
sans lecture humaine indépendante. Zéro sortie signalée pour similarité avec
JuL train ne garantit pas l’originalité. Ce test n’isole pas largeur et profondeur
entre elles ; il compare deux capacités dans une même recette à petit budget.
Ni le test officiel ni la démo n’ont été modifiés.
