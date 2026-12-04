# Jul-GPT : essai exploratoire sur la proximité de domaine

Aucune modification de l’expérience officielle. Comparer à initialisation aléatoire : JuL uniquement (deux phases à budget apparié), échantillon de rap FR non marseillais, échantillon du rap marseillais hors JuL. Dans les deux derniers cas, même affinage sur les 629 chansons JuL train. Fixer la même architecture et le tokenizer officiel pour ce premier essai. Rapprocher le nombre de tokens uniques et la distribution d’époque des corpus de pré-entraînement, puis apparier le nombre de positions optimisées, les étapes, les hyperparamètres et seeds. Le grand corpus FR du benchmark officiel reste inchangé.

Pilote : 1 468 chansons en broad_train, 157 en broad_val ; avant nouveau contrôle des featurings et des doublons proches, 1 812 840 tokens train avec le BPE officiel. Comptage approximatif par égalité du nom d’artiste crédité normalisé : IAM 249, Naps 192, Alonzo 162, Akhenaton 150, SCH 146, Soprano 134, Elams 123, Psy 4 de la Rime 73, Soso Maness 68, Fonky Family 62, Houari 58, Kofs 51. La liste testait également Le 3ème Œil sans résultat ni élargissement par alias. JuL train : 629 chansons, 910 210 tokens. Cette liste décrit une scène musicale et n’est pas un échantillon représentatif du français parlé à Marseille.

Avant entraînement : contrôler le champ features original, les alias et les groupes de doublons, exclure tout titre créditant JuL, les projets collectifs suspects et leurs correspondances. Ne jamais ouvrir le test officiel pour cette exploration ; si des sources externes sont ajoutées, utiliser une vérification d’exclusion avant que leur texte ne soit utilisable pour l’entraînement. Candidats sources externes : LRFAF (aussi Genius, pas de licence annoncée, usage de recherche indiqué), RapCor (sociolexical), lexique de l’Office du tourisme (analyse seulement). Aucune nécessité de les joindre au corpus existant pour ce pilote.

Critère : sur de nouvelles amorces inventées, avec les modèles anonymisés, noter lisibilité, respect de l’amorce, marqueurs de forme rap séparément, répétitions et recopie. Rapporter aussi bits/octet des 79 fichiers validation et coût. Ne pas confondre reprise du registre régional et imitation de JuL. Si le pilote régional n’améliore pas les suites, essayer séparément une config ~3,5 M aléatoire et répéter les bras avec le même budget entre eux ; documenter le surcoût vs 742 528 paramètres. NanoGPT sert de référence technique, aucun poids externe pour le résultat académique. Qwen reste un repère distinct de démo.

## Refaire le comptage des candidats

```bash
python scripts/count_marseille_candidates.py --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json
```

Le filtre est basé sur la scène documentée par l’[Office de tourisme](https://www.marseille-tourisme.com/decouvrez-marseille/culture-et-patrimoine/musique/marseille-et-le-hip-hop/) et la [Philharmonie de Paris](https://philharmoniedeparis.fr/fr/labalise/245-planete-marseille-sur-les-traces-du-rap-marseillais). Ce comptage ne construit pas encore un corpus d’entraînement régional et ne produit aucun score de modèle.

## Vérifier les crédits sur l’archive source

Les fichiers Study ne contiennent pas le champ invité. Une jointure locale validée par identifiant
récupère les crédits (pas les paroles) sur les deux partitions larges. Un deuxième comptage met
à l’écart les mentions explicites de JuL et les signatures collectives prévues pour revue.

```bash
python scripts/extract_marseille_credits.py --data data/train-only --archive data/raw/genius-song-lyrics.zip --out data/train-only/marseille-credits.private.json
python scripts/count_marseille_candidates.py --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --credits data/train-only/marseille-credits.private.json
```

La jointure et le filtrage ne constituent pas encore le jeu d’entraînement régional.

## Lecture à l’aveugle du pilote

[Douze amorces et deux graines](marseille-prompts.json) définies avant génération.
Donner aux petits GPT le même budget de génération et mélanger l’ordre des trois
sorties pour chaque couple amorce/graine. Une sortie vide ou signalée pour
recopie n’est pas repêchée en changeant de graine. Garder les sorties privées.

Noter de 0 à 2 chaque dimension : lisibilité (incompréhensible, partielle,
fluide), respect de l’amorce (hors sujet, lien fragile, suite naturelle) et
forme rap (absente, quelques marques, forme convaincante). Le critère principal
est une note de 2 aux deux premières dimensions. Rapporter séparément les
répétitions, les signaux de recopie, la forme rap et l’accord entre lecteurs.
La présence de régionalismes ne suffit pas à démontrer l’imitation de JuL.

## Pilote apparié, sans test officiel

Le script fabrique deux variantes indépendantes, sans modifier la préparation canonique.
Le témoin JuL n’utilise que les mêmes fichiers JuL train et validation (copiés octet
pour octet dans chaque variante). Les trois modèles lisent la même cartographie
de tokens du BPE JuL ; seules les métadonnées de provenance sont adaptées aux
manifestes distincts.

- Préfiltrage : mentions de JuL ou de collectifs connus, et, pour le comparateur,
  collaborations explicites avec les artistes de la liste régionale. « Autre rap »
  veut dire hors liste et hors collaborations détectées, pas une géographie exhaustive.
- Même classe d’année et volumes en tokens BPE alignés, sans tronquer les titres.
  La réserve nationale échantillonnée est déterministe. Le volume de validation et
  d’entraînement doit différer de moins de 1 % entre les deux corpus de pré-entraînement.
- Déduplication prudente : groupes JuL connus déjà exclus par le split canonique,
  puis comparaison des titres candidats des deux variantes entre eux et aux titres
  JuL train et validation. On conserve les validations avant les entraînements.
  La règle est gloutonne avec les seuils de cinq mots du split canonique ; elle
  ne garantit pas de détecter toute reprise. Le test officiel n’est pas chargé.

Sur l’archive étudiée : **1 434 titres Marseille (1 764 483 tokens)** et
**1 539 titres autre rap (1 764 385 tokens)** pour l’entraînement large, soit
98 tokens d’écart. Ces volumes uniques ne sont pas le budget d’optimisation :
les trois chemins du premier pilote supervisent chacun **819 200 positions**
(600 puis 200 mises à jour), avec 742 528 paramètres et la graine 11.
Le témoin JuL utilise la même recette mais dispose de moins de texte distinct :
cette différence fait partie de la condition JuL seul, pas du contraste entre
les deux corpus de pré-entraînement. Une seule graine ne permet pas de trancher
définitivement ; confirmer un signal sur plusieurs graines.

```bash
python scripts/prepare_marseille_pilot.py --data data/train-only --tokenizer runs/tokenizers/byte_bpe.json --credits data/train-only/marseille-credits.private.json --out runs/marseille-variants
python scripts/run_marseille_pilot.py --variants runs/marseille-variants --config configs/smoke.yaml --out runs/marseille-smoke --smoke
python scripts/run_marseille_pilot.py --variants runs/marseille-variants --config configs/marseille-pilot.yaml --out runs/marseille-pilot
```

Le runner sauvegarde les scores agrégés, un paquet anonyme et sa clé, séparément
et en local. Ne pas publier les paquets, les poids, ni les variantes JSONL.
Les sorties manquantes ou retenues restent des échecs du critère principal, pas
des cas effacés de la comparaison.

## Résultat exploratoire : graine d’entraînement 11

| Condition | Bits/octet sur 79 titres JuL de validation (moins = mieux) | Suites lisibles et dans le sujet | Signaux de recopie |
|---|---:|---:|---:|
| JuL seul | 2,691 | 0/24 | 0/24 |
| Autre rap → JuL | 2,718 | 0/24 | 0/24 |
| Marseille → JuL | 2,714 | 0/24 | 0/24 |

Marseille est à −0,0035 bit/octet par rapport à autre rap, mais à +0,0233
par rapport à JuL seul. Pas de preuve d’un avantage du corpus régional à ce
budget : les trois modèles ont tendance à réutiliser les mêmes fragments
malgré des amorces différentes. Les 72 sorties ont été soumises à une lecture
exploratoire unique (assistant, identités masquées), non à une évaluation
humaine indépendante. Zéro signal de recopie ne garantit pas l’originalité.
Les deux graines de génération ne sont pas des répétitions de l’entraînement.

Les deux constructions indépendantes ont produit exactement les mêmes fichiers.
Les trois branches du test court ont terminé et 37 tests locaux passent.
L’évaluation est restée en validation et le modèle de la démo est inchangé.
