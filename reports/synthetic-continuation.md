# Une petite dose de suites synthétiques améliore-t-elle la continuation ?

Ce pilote de validation prolonge le [diagnostic de fin de ligne](line-stop.md).
Il n'introduit ni modèle externe, ni récompense, ni modification du BPE. La
question principale du projet reste la comparaison entre rap FR → JuL et JuL
seul, pour un GPT initialisé aléatoirement. Cet essai JuL seul n'y répond pas.

## Protocole

- Même point de départ pour les deux bras : checkpoint BPE 1 024, 3,45 M de
  paramètres, entraîné sur JuL puis affiné pour finir une ligne. Attention et
  contexte inchangés. Optimiseur réinitialisé de la même façon pour les deux
  bras ; 100 mises à jour supplémentaires, graine 1709, LR maximale 0,00015.
- **Témoin** : 102 400 cibles réelles. **Mixte** : 89 600 cibles réelles, 6 400
  cibles synthétiques de registre courant et 6 400 d'argot, soit 12,5 %
  synthétique au total. On apparie les positions supervisées, pas le calcul ni
  les octets. Les amorces fournissent le contexte mais ne sont pas notées.
- 40 exemples écrits pour ce test, 20 par registre. Pas de paroles, pas de
  liste de mots imposés ni de paires négatives dans le train. Le même petit
  jeu est rééchantillonné : un gain ne prouverait pas une généralisation large.
- 79 titres JuL de validation. Génération libre avec le même décodage qu'au
  [pilote BPE](bpe-2048.md), plus huit situations inédites (quatre par registre,
  deux graines chacune). Les amorces d'entraînement et d'évaluation sont
  distinctes. Lecture interne à l'aveugle des sorties, séparément par groupe.
- Une bonne réponse doit être compréhensible et prolonger la situation.
  L'argot ni la rime ne suffisent, et ne sont pas requis pour réussir. Ce
  diagnostic ne juge pas la fidélité stylistique à JuL. Le test officiel
  n'est pas monté, la démo n'est pas modifiée.

## Résultats

| Mesure | Témoin | Mixte |
|---|---:|---:|
| Validation, bits par octet | 2,923 | 2,927 |
| Suites lisibles et pertinentes, amorces historiques | 0 / 24 | 0 / 24 |
| Suites lisibles et pertinentes, amorces avec argot | 0 / 8 | 0 / 8 |
| Suites lisibles et pertinentes, amorces inédites | 0 / 16 | 0 / 16 |
| Suites vides / signalées (sur 48) | 4 / 1 | 4 / 0 |

Les deux bras produisent encore surtout des fragments peu compréhensibles
qui ignorent la situation. Le petit ajout supervisé n'a pas amélioré la
génération dans cet essai. Cela ne permet pas de trancher sur un corpus
synthétique plus large ou un autre dosage ; rien ne justifie de promouvoir
cette recette ni de passer à une récompense automatique à cette étape.

Voir les [mesures agrégées](synthetic-aggregate.json).

## Reproduire

Préparer les données train/validation Marseille et le checkpoint du bras
`stop` selon le [pilote de fin de ligne](line-stop.md), puis lancer :

```bash
python scripts/run_synthetic_continuation.py --data /chemin/variante-marseille-sans-test \
  --parent /chemin/line-stop/stop/last.pt --out /chemin/pilote-synthetique
```

Lire d'abord `blind.private.json`, puis joindre les notes via
`key.private.json`. Les checkpoints, les générations et les données de
paroles restent locaux ; seuls le code, les exemples écrits et les résultats
agrégés sont versionnés.
