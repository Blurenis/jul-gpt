# Modèles L du transfert sur le test officiel

Le [transfert](transfer.md) avait été mesuré sur la validation seulement.
Cette évaluation note les mêmes checkpoints, sans réentraînement, sur les 79
titres JuL du test officiel, avec le même protocole que le
[pilote](pilot/resultats.md), et les compare au n-gramme.

**Résultat principal.** Tous les GPT L battent le n-gramme. Le pré-entraînement
sur le rap FR apporte le gros du gain : -0,416 bit/octet contre JuL seul
(IC 95 % : [-0,464 ; -0,371]). L'affinage sur JuL, tel qu'il a été réglé,
dégrade légèrement la prédiction (+0,031, IC 95 % : [+0,023 ; +0,039]) mais
rapproche le style des chansons de JuL.

## Protocole

- Archive Kaggle d'empreinte `0aaf6297…`, manifeste `2b971ee39fb3…`,
  `target_test` = 79 titres (`e36f7b2a…`) : identiques au pilote.
- Tokenizer BPE octet 1 024 `8e38da5c…`, identique au transfert.
- Checkpoints `best.pt` du transfert (meilleur point sur la validation), repris
  tels quels. Une graine (11).
- n-gramme réentraîné avec les réglages du pilote (ordre 5, force 5). Il
  retrouve exactement le score du pilote (2,114), ce qui confirme qu'il s'agit
  des mêmes chansons de test.
- `scripts/evaluate.py` puis `scripts/compare.py` : bits par octet UTF-8,
  bootstrap apparié par chanson, 4 000 tirages, graine 7123. Génération :
  4 amorces, 2 graines, température 0,9, top-p 0,95, 160 jetons.
- Colab, GPU T4, Python 3.13.18, PyTorch 2.14.1+cu130, tokenizers 0.23.3.

## Résultats sur le test

| Modèle | Recette | Bits/octet | IC 95 % (chansons) |
|---|---|---:|---|
| `ngram` | n-gramme caractères, ordre 5 | 2,114 | [2,066 ; 2,167] |
| `jul_seul` | L, JuL seul, affinage en petits lots (A finetune) | 1,800 | [1,745 ; 1,854] |
| `jul_seul_gros_lots` | L, JuL seul, lots de 128 (A matched) | 1,814 | [1,764 ; 1,864] |
| `rapfr_sans_jul` | L, rap FR seul, aucun jeton JuL (B pretrain) | **1,353** | [1,308 ; 1,397] |
| `rapfr_puis_jul` | L, rap FR puis affinage JuL (B finetune) | 1,384 | [1,337 ; 1,429] |

| Contraste (second - premier) | Écart | IC 95 % |
|---|---:|---|
| `ngram` → `jul_seul` | -0,314 | [-0,340 ; -0,290] |
| `ngram` → `rapfr_puis_jul` | -0,730 | [-0,785 ; -0,681] |
| `jul_seul` → `rapfr_puis_jul` | -0,416 | [-0,464 ; -0,371] |
| `rapfr_sans_jul` → `rapfr_puis_jul` | +0,031 | [+0,023 ; +0,039] |

Tous les contrastes : [paired_bpb.csv](test-transfer/paired_bpb.csv). Scores,
style et coûts par modèle : [models.csv](test-transfer/models.csv).

## Lecture

1. **Un GPT correctement entraîné bat la référence.** Même sans
   pré-entraînement, L sur JuL seul gagne 0,31 bit/octet sur le n-gramme. Le
   pilote concluait l'inverse parce que ses GPT étaient sous-entraînés (voir
   [taille et budget](size-budget.md)).
2. **Le pré-entraînement tient sur le test.** Le gain mesuré en validation
   (0,42) se retrouve à l'identique sur le test.
3. **L'affinage JuL ne s'est pas transféré au test.** En validation,
   l'affinage semblait gagner 0,03 sur le modèle pré-entraîné (1,325 contre
   1,353). Sur le test, il perd 0,03. Le point retenu avait été choisi sur la
   validation, et le taux de 3e-4 était déjà jugé trop fort dans le
   [transfert](transfer.md).
4. **L'affinage rapproche le style.** Contre les chansons de test, la
   similarité TF-IDF passe de 0,337 à 0,392 et la divergence de mots de 0,560 à
   0,531. Les suites sont aussi plus répétitives (distinct-2 de 0,796 à
   0,709). Huit suites par modèle : indication seulement.
5. **JuL seul recopie.** 2 suites sur 8 de `jul_seul` sont signalées par
   l'audit de recopie contre JuL train, aucune pour les autres modèles.

## Choix du modèle final

`rapfr_puis_jul` : il prédit presque aussi bien que `rapfr_sans_jul`, bat
nettement JuL seul et le n-gramme, et c'est le seul qui combine le corpus large
et la cible JuL. Le coût est un pré-entraînement d'environ 1 h 45 sur T4
(114,7 M jetons, environ 7 fois le chemin de JuL seul), pour 11 M de paramètres.

## Limites

- Une seule graine : les intervalles décrivent le tirage des chansons, pas la
  variabilité de l'entraînement.
- Budgets de calcul différents entre JuL seul et rap FR puis JuL ; JuL seul
  sature avant (voir [transfert](transfer.md)).
- Les mesures de style portent sur 8 suites courtes par modèle.
- Le test a maintenant été utilisé. Un nouveau réglage de l'affinage (par
  exemple un taux de 3e-5) doit être choisi sur la validation, et son score de
  test présenté comme une seconde lecture.

## Reproduire

Après [la procédure](../docs/reproduce.md) et [run_transfer.sh](../scripts/run_transfer.sh) :

```bash
bash scripts/run_test_eval.sh
```

Les sorties détaillées, dont les textes générés, restent dans `runs/`, ignoré
par Git.
