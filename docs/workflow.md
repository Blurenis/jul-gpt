# Organisation du projet et des branches

- `main` : version stable, démontrable et ligne de remise à l’enseignante.
- `develop` : intégration. Quand plusieurs chantiers sont prêts, on y vérifie qu’ils fonctionnent ensemble.
- `feat/*` : branches temporaires, créées à partir de `develop` pour un chantier précis. L’ancien chantier data est intégré dans `develop` ; créer une nouvelle branche au besoin.

Le flux est `feat/* → develop → main`, avec une PR et une relecture par un autre membre de l’équipe. Ne pas fusionner directement dans `main`. Après fusion, vérifier que les commits utiles sont accessibles depuis `develop`, puis supprimer la branche de chantier. Pour des PR empilées, intégrer la pile dans le bon ordre et ne supprimer aucune branche encore utilisée comme base.

## Arborescence

| Chemin | Rôle |
| --- | --- |
| `scripts/` | Scripts exécutables de préparation, puis commandes d’entraînement et d’évaluation |
| `data/splits/` | Identifiants, affectations et scores de similarité, sans paroles |
| `tests/` | Tests reproductibles ; les tests data sont sur données synthétiques |
| `docs/` | Méthodologie et workflow d’équipe |
| `src/`, `notebooks/`, `app/`, `reports/` | Code des modèles, analyses, démo et comptes rendus ; les pilotes de validation sont indexés dans [le carnet des expériences](../reports/experiments.md) |

Ne pas versionner les originaux Kaggle, les corpus nettoyés, les poids, ni les secrets.
