# Démo locale Jul-GPT

Après avoir reproduit les entraînements et le tokenizer du protocole :

```bash
python app/demo.py --runs runs/pilot --tokenizer runs/tokenizers/byte_bpe.json
```

Ouvrir http://127.0.0.1:8765 sur la même machine. Le serveur ne se rend pas public, ne stocke pas les amorces et ne charge que des checkpoints locaux de confiance. La démo ne lit aucun titre de test ni fichier de paroles. Les poids et le tokenizer ne sont pas inclus dans le dépôt.

## Parcours en 45 secondes

1. Saisir une amorce inédite courte, sans copier une chanson.
2. Comparer les cinq prochains caractères ou fragments les plus probables.
3. Distinguer les pourcentages calculés avant le filtrage de la continuation tirée au hasard. Garder la même amorce et la même graine pour expliquer une différence.
4. Signaler un cas de répétition, de rupture syntaxique ou de sortie très courte si présent. Les trois modèles restent expérimentaux.

Le n-gramme prédit des caractères ; les GPT prédisent des fragments BPE. Leurs probabilités de prochain symbole ne sont pas directement comparables. Les réglages de tirage ne réentraînent aucun modèle et ne changent pas les scores de l’expérience. Les durées locales incluent le calcul des prédictions et la génération, avec un budget de 32 symboles propres à chaque modèle. Elles ne constituent pas une comparaison à longueur de texte identique.

## Avant la soutenance

- Figurer au README global les commandes pour les données, l’entraînement, l’évaluation et la démo ; vérifier les dépendances épinglées et les exécutions des notebooks.
- Pour justifier la complexité, mesurer le temps à longueur de sortie équivalente, le coût des poids et la qualité sur des continuations évaluées en aveugle.
- Répéter hors ligne sur la machine de présentation ; garder une courte vidéo de secours.

## Studio guidé facultatif

Le labo original et sa comparaison entraînée depuis zéro restent à la racine. Le studio utilise **Qwen2.5-1.5B-Instruct**, explicitement étiqueté référence externe. Il n'est ni entraîné sur le split de Jul-GPT ni inclus dans les comparaisons de petits GPT à budget égal. Aucun appel réseau n'est effectué lors de la génération.

```bash
python -m pip install -r requirements.txt -r app/requirements-guided.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir checkpoints/qwen15
python app/demo.py --runs runs/pilot --tokenizer runs/tokenizers/byte_bpe.json --guided-checkpoint checkpoints/qwen15
```

Ouvrir http://127.0.0.1:8765/studio. Le modèle externe n'est chargé qu'avec --guided-checkpoint. Il prend quelques secondes par amorce sur le CPU d'essai et les textes restent des brouillons. Voir la [fiche officielle Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
