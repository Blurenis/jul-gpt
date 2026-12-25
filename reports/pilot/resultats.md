# Jul-GPT : expérience à budget fixé

À budget égal, le pré-entraînement ne donne pas de gain sur ce test : C prédit les chansons moins bien que B-matched.

**Contraste principal C − B-matched : +0,023 BPB (IC 95 % : [+0,020 ; +0,026]).**
Contraste secondaire C − B (budget non égal) : -0,282 BPB (IC 95 % : [-0,287 ; -0,277]).
Le BPB mesure la surprise moyenne par octet UTF-8 : plus bas est meilleur. Les intervalles sont obtenus par 4 000 rééchantillonnages appariés des 79 chansons, conditionnellement à ces trois graines.

## Résultats sur le même test

| Modèle | Description | Graines | BPB moyen | Écart-type graines | Positions prédites, entraînement |
|---|---|---:|---:|---:|---:|
| A | n-gramme caractères (ordre 5) | 1 | 2,114 | n/a | 2 161 365 (caractères et fins de chanson) |
| B | GPT JuL seul | 3 | 3,210 | 0,004 | 204 800 |
| C | GPT rap FR puis JuL | 3 | 2,928 | 0,007 | 409 600 |
| B-matched | GPT JuL seul en deux phases, budget égal à C | 3 | 2,906 | 0,008 | 409 600 |
| B-half | GPT sur un sous-ensemble des groupes JuL | 3 | 3,211 | 0,008 | 204 800 |

### Sensibilité aux graines, contraste principal

| Graine | C | B-matched | Différence C − B-matched |
|---|---:|---:|---:|
| 11 | 2,926 | 2,899 | +0,026 |
| 23 | 2,923 | 2,904 | +0,020 |
| 37 | 2,936 | 2,914 | +0,022 |

### Diagnostic descriptif par longueur

Tiers définis seulement par le nombre d’octets des chansons de test. Écart moyen apparié en BPB, sans test de significativité séparé.

| Tiers | Titres | C − B-matched |
|---|---:|---:|
| Courts | 26 | +0,025 |
| Intermédiaires | 26 | +0,025 |
| Longs | 27 | +0,020 |

### Génération et risque de recopie

Les statistiques lexicales et l’audit de recopie sont exploratoires. Les seuils de recopie sont des signaux à vérifier, pas une preuve d’originalité ni de plagiat. Aucun jugement humain de style, cohérence ou qualité n’a encore été recueilli.

| Modèle | Sorties signalées / sorties auditées |
|---|---:|
| A | 0 / 8 |
| B | 0 / 24 |
| C | 0 / 24 |
| B-matched | 0 / 24 |
| B-half | 0 / 24 |

## Reproduction et limites

- 629 titres JuL pour l’apprentissage, 79 pour la validation, 79 pour le test (79 groupes distincts) ; 99 760 titres rap d’autres artistes pour l’apprentissage large. Toutes les phases d’entraînement ont été terminées sans fichier de test dans leur répertoire d’entrée.
- Graines 11, 23 et 37, 200 mises à jour par phase, 1 024 positions prédites par mise à jour, 742 528 paramètres, BPE octets appris uniquement sur les chansons JuL d’entraînement. C et B-matched réinitialisent l’optimiseur au changement de phase.
- Exécution sur CPU, PyTorch 2.6.0+cpu, Python 3.12.16, commit `7331e1d6e3d2c182266ca436fec34e797dc6d238`.
- Empreinte des données : `2b971ee39fb38348fdefcbf2328a577c2719ca4eea671e6e36a601eca20ff527`. Empreinte de la configuration : `622a780a9e83d52d045816368a56966c1909d6f2f1937aec40a6031df21f2ebd`.
- Analyse limitée à ce catalogue annoté et à ce petit budget. Les intervalles ne reflètent ni un nouveau tirage des graines, ni un nouveau catalogue. Les titres longs pèsent davantage dans le BPB total. La capacité à prédire des chansons annotées ne suffit pas à démontrer l’imitation du style.
- L’archive contient uniquement des résultats agrégés, sans paroles, extraits générés, données brutes, tokenizer ni checkpoint.
