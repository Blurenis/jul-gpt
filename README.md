# Jul-GPT

Projet NLP : est-ce que pré-entraîner un petit GPT sur du rap francophone puis l’affiner sur JuL améliore les résultats par rapport au même GPT entraîné sur JuL seul ?

Comparaison sur les mêmes chansons de test : n-gramme de caractères, GPT JuL-seul, et GPT pré-entraîné puis affiné. Les résultats d’entraînement ne sont pas encore disponibles.

- [Dataset, split et reproduction](docs/data.md)
- [Notebook exploratoire exécuté](notebooks/01_eda.ipynb)
- [Organisation Git et arborescence](docs/workflow.md)
- [Split et exclusions de pré-entraînement](data/splits/)

## Controlled Rap Study

- [Protocole expérimental](reports/protocol.md), [architecture](reports/architecture.md) et [évaluation](reports/evaluation.md).
- [Notebook exploratoire du pipeline Study](notebooks/01_eda_study.ipynb) : utilise le corpus fingerprinté que produit `scripts/prepare_data.py`. Ne pas confondre cette partition avec les manifestes CSV et le notebook exécuté ci-dessus : le code ne les partage pas encore. Pour comparer des scores, utiliser la même partition pour tous les modèles.
- Étude complète : `python -m pip install -r requirements.txt`. Exploration seule : `python -m pip install -r requirements-eda.txt`.

Équipe : Jérémie Ondzaghe, Léo Merville et Prathmesh Singh Chouhan.
