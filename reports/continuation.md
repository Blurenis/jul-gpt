# Qualité des continuations : diagnostic exploratoire

Ces essais utilisent la validation JuL (79 titres) et des amorces inédites. Ils ne rouvrent pas le test officiel et ne modifient pas les conclusions du pilote. Le BPB mesure la prédiction du texte de référence, pas la qualité d’une suite libre.

| Essai | Bits/octet sur validation | Suite lisible et dans le sujet |
|---|---:|---:|
| N-gramme de caractères | 2,088 | 0/12 |
| GPT JuL seul, 1 600 mises à jour | 2,396 | Non noté dans cette série |
| GPT JuL avec environ 25 % de fenêtres commençant au début, 1 600 mises à jour | 2,392 | Non noté dans cette série |
| Même essai, 4 800 mises à jour | 2,113 | 0/12 |
| GPT rap FR 6 000 → JuL 2 000, une graine | 2,098 | 0/12 |
| Qwen2.5-1.5B-Instruct, studio guidé (référence externe) | Non comparé | 8/12 |

Les fractions sont un jugement interne sur les mêmes 12 amorces inventées, pas une évaluation indépendante. Les budgets et unités de génération ne sont pas identiques entre familles. Qwen reçoit une instruction et des exemples inventés ; il n’est pas mis en compétition à budget égal et n’entre pas dans l’étude depuis zéro. Le dernier essai GPT utilisait 8 192 000 positions prédites, une graine (11), 742 528 paramètres. Aucun des 12 résultats n’a dépassé les seuils de l’audit de recopie contre les 629 titres JuL et 99 760 titres rap FR d’entraînement ; ce petit audit ne démontre pas l’originalité.

## Ce qui échoue

- Les modèles peuvent prédire des fragments plausibles localement, mais produire des raccords syntaxiques cassés ou revenir aux mêmes bouts de phrases après des amorces différentes.
- À trajectoire identique, la validation JuL seul progresse de 2,737 à 2,396 BPB entre 400 et 1 600 mises à jour. Les collisions de sorties diminuent, mais le gain numérique ne suffit pas à obtenir des suites convaincantes.
- Forcer régulièrement une fenêtre du vrai début d’une chanson améliore peu la validation à 1 600 mises à jour. Ni le filtrage des mots ni un reclassement simple n’ont résolu la cohérence dans nos premiers essais.

## Reproduire le biais de début du morceau

Après [préparation des fichiers et du tokenizer](../docs/reproduce.md), utiliser le réglage
`prefix_probability: 0.25` de `configs/quality-prefix.yaml` (phase artiste seulement).
Le tirage du début est indépendant du tirage uniforme et son état suit les checkpoints lors d’une reprise.
La config historique publiée sans ces paramètres échantillonnait uniformément et ne reproduisait pas l’essai local.
Vérifié sur le corpus réel : après les 400 premières mises à jour, les pertes train et validation
coïncident exactement avec l’essai local historique sur CPU (hors chronométrage).

```bash
python scripts/train_gpt.py --stage artist --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --config configs/quality-prefix.yaml --seed 11 --device cpu --out runs/quality-prefix
```

## Reproduire le dernier essai

Créer `data/train-only` et le tokenizer en suivant [l’exécution du pilote](../docs/reproduce.md), puis lancer :

```bash
python scripts/train_gpt.py --stage pretrain --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --config configs/quality-extended.yaml --seed 11 --device cpu --out runs/quality-v3/pretrain
python scripts/train_gpt.py --stage finetune --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --config configs/quality-extended.yaml --seed 11 --device cpu --init runs/quality-v3/pretrain/last.pt --out runs/quality-v3/finetune
python scripts/score_extended_validation.py --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --checkpoint runs/quality-v3/finetune/last.pt
```

Le script ne publie que l’agrégat. Les textes bruts restent hors Git. Les suites futures sont décrites dans le [protocole Marseille](marseille.md).
