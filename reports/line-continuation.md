# Entraîner à partir de débuts de lignes

L’essai ne répète pas le [biais des vrais débuts de morceaux](continuation.md).
Il prend entre 3 et 8 mots au début d’une ligne existante, avec au moins deux
mots à compléter sur la ligne. Le contexte contient cette amorce, mais le calcul
de la perte ne pénalise que la prédiction de la suite. Les titres restent séparés.
L’objectif témoin conserve les fenêtres aléatoires et prédit tous leurs symboles.

Les deux bras repartent du même checkpoint JuL-seul (`matched`, 600 mises à jour,
3 454 464 paramètres), avec un nouvel optimiseur. Ils font chacun 400 mises à
jour, 409 600 positions supervisées d’affinage, un contexte de 128 et la graine
11. L’amorce masquée coûte tout de même du calcul : nombre de positions
supervisées égal ne signifie pas durée CPU identique. Ce premier essai mesure
l’effet combiné de l’échantillonnage en début de ligne et du masquage de
l’amorce, sans distinguer leurs contributions.

## Reproduire et évaluer

Préparer le checkpoint initial et la variante avec [la comparaison de capacité](capacity.md).
Ne pas monter le test officiel. Choisir des répertoires frais sous `runs/`.

```bash
data=runs/marseille-variants/marseille
parent=runs/capacity/matched/last.pt
for arm in control continuation; do
  python scripts/train_gpt.py --stage finetune --data "$data" --tokenizer "$data/tokenizer.json" --config "configs/jul-line-$arm.yaml" --seed 11 --device cpu --init "$parent" --out "runs/line/$arm"
done
python scripts/compare_line_continuation.py --data "$data" --run runs/line --out runs/line/evaluation
```

Critère principal : une suite à la fois lisible et dans le sujet en lecture
anonymisée sur 12 amorces inédites et 2 graines de génération. Mesures
secondaires : bits/octet sur les 79 titres de validation et perte sur les
suites de maximum 32 tokens après un début de ligne tenu à l’écart (jusqu’à
deux exemples par titre, déterministes et identiques entre bras). Les sorties
signalées ou vides ne sont pas remplacées. Aucun poids, texte privé ni résultat
par titre n’est publié.

Diagnostic complémentaire : pour une même vraie suite, substituer une amorce
d’un autre titre, de même longueur en tokens, et mesurer si la vraie amorce
donne une perte plus faible. Cela probe la sensibilité à l’amorce sans mesurer
la qualité d’une suite libre.

## Résultat exploratoire

| Objectif d’affinage | Bits/octet sur texte complet | Nats/token sur les suites de lignes | Vraie amorce préférée | Suites libres lisibles et dans le sujet |
|---|---:|---:|---:|---:|
| Fenêtres aléatoires | 2,4414 | 4,0440 | 124/154 | 0/24 |
| Débuts de lignes, perte sur la suite | 2,4430 | 4,0395 | 133/154 | 0/24 |

Sur 158 exemples de suites, 154 avaient une amorce d’un autre morceau de même
longueur. L’écart moyen de perte entre l’amorce substituée et la vraie était
de 0,0776 nat/token chez le témoin et de 0,0820 pour le modèle conditionné.
Il existe un petit signal de sensibilité à l’amorce sur cet essai, mais
aucun gain visible en génération libre : mots déformés, ruptures syntaxiques
et fragments répétés restent fréquents. Les 48 sorties ont été examinées par
l’assistant avec identités masquées, pas par plusieurs lecteurs indépendants.
Aucune sortie n’a été signalée par l’audit de recopie contre JuL train
(ce qui ne garantit pas l’originalité).

Indicatif sur CPU : 69,3 s pour l’affinage témoin, 87,5 s pour l’affinage
conditionné. Par bras, 409 600 positions supervisées à cette étape, mais
409 958 et 480 431 positions denses traitées respectivement. Les différences
de coût ne sont donc pas des différences de budget de cibles.

Les 39 tests passent, dont reprise déterministe et contrôle du masque de perte.
Ce résultat n’est pas une raison de remplacer la démo ; le test officiel
reste inchangé et non utilisé dans cet essai.
