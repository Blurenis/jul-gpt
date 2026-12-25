# Jul-GPT

Projet NLP : est-ce que pré-entraîner un petit GPT sur du rap francophone puis l’affiner sur JuL aide davantage que d’entraîner le même GPT sur JuL seul ?

**Dernier résultat sur le test officiel (79 titres) :** avec les modèles L, le n-gramme atteint 2,114 bits/octet, le GPT JuL-seul 1,800, le rap FR sans JuL 1,353 et le rap FR → JuL 1,384. Le transfert améliore la prédiction, mais ce test utilise une seule graine et des budgets d’entraînement différents ; il ne démontre ni un effet causal à budget égal ni une amélioration de la qualité des textes. [Rapport final et résultats détaillés](reports/test-transfer.md).

**Résultat du pilote : à budget égal, aucun gain sur le test.** Le GPT JuL-seul obtient 2,906 bits/octet, contre 2,928 pour rap FR → JuL (plus bas = mieux). Le n-gramme atteint 2,114. La qualité des continuations est une question distincte.

| Pour… | Ouvrir |
|---|---|
| Voir le résultat, les intervalles et les limites | [Rapport du pilote](reports/pilot/resultats.md) |
| Explorer les résultats par graine et les 72 relevés d’entraînement, sans poids | [Tableau interactif hors ligne](reports/pilot/explorateur.html), à ouvrir dans un navigateur après clonage ou téléchargement du fichier |
| Tester une amorce, les cinq prochains symboles et une suite | [Démo locale](app/README.md) |
| Comprendre les erreurs de continuation et la suite du projet | [Carnet des expériences](reports/experiments.md) |
| Reproduire les données, l’entraînement et l’évaluation | [Données et split](docs/data.md) · [Exécution du pilote](docs/reproduce.md) |

## Méthodes et livrables

- [EDA exécutée](notebooks/01_eda.ipynb) et [EDA Study](notebooks/01_eda_study.ipynb) ; [split et exclusions](data/splits/).
- [Protocole](reports/protocol.md), [architecture](reports/architecture.md), [évaluation](reports/evaluation.md) et [grille de lecture humaine](reports/human_evaluation.md).
- [Soutenance](reports/defense.md), [organisation Git](docs/workflow.md) et [périmètre de publication](reports/data_rights.md).

Les paroles, tokenizers entraînés, poids et continuations générées ne sont pas publiés. Le studio guidé facultatif utilise un modèle externe et ne fait pas partie du résultat scientifique du projet.

Équipe : Jérémie Ondzaghe, Léo Merville et Prathmesh Singh Chouhan.
