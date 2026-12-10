# Entraîner sur un GPU Colab gratuit

Leçons pratiques tirées de l'[étude taille](../reports/size-budget.md) et de
l'[expérience de transfert](../reports/transfer.md), toutes deux lancées sur un
T4 de Colab gratuit.

## Le quota tombe sans prévenir

- Le 10/12/2026, Colab a coupé la session pour « limites d'utilisation » après
  environ 3 h 40 de GPU dans la journée. Le disque `/content` est alors perdu.
- Tout ce qui doit survivre va dans Google Drive : copier `runs/` vers le Drive
  toutes les 5 minutes (par exemple `rsync -a runs/ /content/drive/MyDrive/jul-gpt/runs/`
  dans une boucle en arrière-plan).
- Après une coupure, recopier le dossier depuis le Drive et relancer la même
  commande avec `--resume` : l'entraînement reprend au dernier contrôle
  sauvegardé (`last.pt`).
- Sauvegarder aussi les données préparées (`data/train-only`, environ
  300 Mo) dans le Drive privé : cela évite de retélécharger l'archive Kaggle et
  10 minutes de préparation. Ce dossier contient des paroles : il ne doit
  jamais être partagé ni publié ([droits des données](../reports/data_rights.md)).

## Lancer et suivre un long entraînement

- Lancer les entraînements longs en arrière-plan pour ne pas bloquer le carnet :

  ```python
  import subprocess
  subprocess.Popen(["python", "scripts/train_gpt.py", ...],
                   stdout=open("train.log", "w"), stderr=subprocess.STDOUT,
                   start_new_session=True)
  ```

- Suivre la progression dans `history.jsonl` du dossier de sortie (une ligne
  par évaluation). Un `grep` en pipe sur le journal met les lignes de
  progression en tampon : le journal paraît figé alors que l'historique avance.

## Ordres de grandeur sur T4, modèle L (11 M de paramètres)

| Mesure | Valeur |
|---|---|
| Lots de 128 × 128 sur JuL (jetons en cache) | 0,59 s par pas |
| Lots de 128 × 128 sur le rap FR (tokenisation à la volée) | 0,89 s par pas |
| Corpus rap FR filtré | environ 109 M jetons, 2,32 octets par jeton avec le BPE JuL |
| Un passage sur le rap FR | environ 6 700 pas de 16 384 jetons, soit 1 h 40 |
| Lots de 8 × 128 sur JuL, 5 000 pas | environ 5 min |

La génération et le calcul des scores de L tournent très bien sur processeur
(4 modèles × 2 suites en 49 s) : garder le GPU pour l'entraînement.
