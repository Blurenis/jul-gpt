# Organisation du projet et des branches

- `main` : version stable, démontrable et ligne de remise à l’enseignante.
- `develop` : intégration. Quand plusieurs chantiers sont prêts, on y vérifie qu’ils fonctionnent ensemble.
- `feat/data` : données, préparation reproductible et prévention des fuites. Ouvrir une PR vers `develop`.
- Branches futures à créer à partir de `develop` selon les besoins : `feat/baseline`, `feat/gpt`, `feat/evaluation` et `feat/demo`.

Le flux est `feat/* → develop → main`, avec une PR et une relecture par un autre membre de l’équipe. Ne pas fusionner directement dans `main`. Les branches futures ne sont pas nécessaires tant que leurs chantiers n’ont pas commencé.

## Arborescence

| Chemin | Rôle |
| --- | --- |
| `scripts/` | Scripts exécutables de préparation, puis commandes d’entraînement et d’évaluation |
| `data/splits/` | Identifiants, affectations et scores de similarité, sans paroles |
| `tests/` | Tests reproductibles ; les tests data sont sur données synthétiques |
| `docs/` | Méthodologie et workflow d’équipe |
| `src/`, `notebooks/`, `app/`, `reports/` | À créer quand les modèles, l’EDA, la démo et les livrables avancent |

Ne pas versionner les originaux Kaggle, les corpus nettoyés, les poids, ni les secrets.
