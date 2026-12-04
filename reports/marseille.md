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
