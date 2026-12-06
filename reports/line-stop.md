# Apprendre la fin d’une ligne sans changer Jul-GPT

Cet essai ne remplace ni la continuation de rap libre ni la comparaison
rap FR → JuL contre JuL seul. C’est le premier test de la
[priorisation](learning-priorities.md) : le plus petit changement capable
de vérifier si une fin explicite aide le modèle à écrire une idée courte.

Entraîner à partir des mêmes débuts de lignes et du même checkpoint JuL seul de
3 454 464 paramètres après 600 mises à jour. Témoin : apprendre à poursuivre
au-delà de la ligne ([PR précédente](line-continuation.md)). Variante : enlever
la suite des lignes suivantes, ajouter EOS après la vraie fin et ne superviser
que les tokens de la suite. Ne jamais fabriquer de fin quand le budget coupe
le suffixe. Les deux affinages ont 400 mises à jour et 409 600 tokens supervisés.
La variante comporte des exemples plus courts et par conséquent plus d’amorces
vues et un coût différent : ce n’est pas une isolation du seul token EOS.

## Mesures

- Génération libre sur les 12 amorces gelées × 2 graines. Critère principal :
  une seule suite lisible, non vide et pertinente pour l’amorce. On mesure
  aussi l’arrêt EOS réellement émis et s’il reste sur une ligne, séparément
  de la cohérence. Un arrêt trop tôt n’est pas un succès de qualité.
- À côté, huit exemples inventés de
  [contrastes](line-contrast.json) opposent une suite cohérente à une suite
  grammaticale tirée d’une autre amorce. Une préférence compare les
  log-vraisemblances moyennes par token, sans EOS ; ce petit lot n’est pas
  utilisé pour apprendre. Il indique une tendance, pas un score de style.
- Validation JuL : perte sur les fins de ligne de référence (EOS inclus si
  dans le budget de 32 tokens), et BPB sur les titres complets. Le second
  garde son sens pour l’objectif original ; il n’est pas censé favoriser
  un modèle à qui l’on enseigne de s’arrêter à chaque ligne.

## Reproduire

Reprendre le témoin et son point de départ dans [l’essai précédent](line-continuation.md).
Garder uniquement les dossiers train/validation visibles.

```bash
data=runs/marseille-variants/marseille
python scripts/train_gpt.py --stage finetune --data "$data" --tokenizer "$data/tokenizer.json" --config configs/jul-line-stop.yaml --seed 11 --device cpu --init runs/capacity/matched/last.pt --out runs/line-stop/stop
python scripts/compare_line_stop.py --data "$data" --previous runs/line/continuation/last.pt --run runs/line-stop --out runs/line-stop/evaluation
```

Publier seulement les agrégats. Les sorties privées, poids et données brutes
ne sont pas versionnés.

## Résultat exploratoire

| Mesure | Suite au-delà de la ligne | Fin explicite |
|---|---:|---:|
| Arrêt EOS sous 32 tokens | 0/24 | 24/24 |
| Sortie non vide sur une ligne avec EOS, avant filtre | 0/24 | 22/24 |
| Suite libre lisible et dans le sujet, lecture anonymisée unique | 0/24 | 0/24 |
| Préfère la suite cohérente au leurre inventé | 4/8 | 4/8 |
| Nats/token sur 158 fins de ligne de validation | 5,563 | 4,005 |
| Bits/octet sur les 79 titres complets de validation | 2,443 | 2,870 |

L’apprentissage de l’arrêt marche, pas celui de la cohérence. La variante
a deux sorties vides et une sortie signalée pour similarité avec JuL train
(la continuation a zéro signal). La lecture exploratoire de l’assistant,
avec les identités masquées, ne vaut pas une évaluation indépendante.
Le signal d’arrêt coûte ici plus de calcul à budget supervisé égal :
227 s contre 88 s d’affinage CPU ; longueur médiane générée 14 contre 32 tokens.
L’étape courte vaut comme diagnostic, pas comme remplacement de la démo :
continuer une chanson requiert toujours une recette capable de tenir le fil.
41 tests passent. Le test officiel n’a pas été ouvert.
