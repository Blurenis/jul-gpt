# Priorités d’apprentissage : garder la question Jul-GPT

L’objectif final reste un GPT entraîné depuis zéro qui poursuit du rap en français
avec des traits de JuL. La question reste : le pré-entraînement rap français
avant l’affinage JuL aide-t-il, par rapport à JuL seul à budget apparié ?
Terminer une ligne est un **diagnostic**, pas une réduction du projet. Si une
méthode est retenue, l’appliquer symétriquement aux deux conditions et réévaluer
la forme rap séparément de la fluidité. Ne jamais ajuster sur le test officiel.

## Ordre

1. **Rendre la tâche de génération explicite.** Une amorce, le reste de la ligne,
   puis un vrai signal de fin. Ne pas juger la cohérence par le signal d’arrêt :
   une suite vide ou inachevée est un échec. Contrôler la préférence pour une
   vraie suite face à une suite grammaticale hors sujet.
2. **Tester la segmentation avant de changer de modèle.** Comparer BPE 1 024 et
   2 048 appris sur JuL train uniquement. Un vocabulaire plus grand change aussi
   la matrice de mots et le nombre d’octets vus par token ; séparer le diagnostic
   de segmentation de l’ablation de génération et documenter budget, octets et
   coût. Ne pas épingler mécaniquement des mots rares. Voir le [test apparié
   de génération BPE 1 024 / 2 048](bpe-2048.md).
3. **Entraînement supervisé sur exemple synthétique**, et seulement ensuite
   préférences ou renforcement si une mesure fiable existe. Paires inventées
   dans des situations variées, avec et sans argot et sans reprendre de paroles.
   Commencer avec un faible apport, des exemples sans argot et un témoin sans
   données synthétiques ; garder des situations inédites pour la validation.
   Pour les préférences, donner **le même mot** aux deux candidats quand on teste
   un terme. Ne pas récompenser la présence de « wesh » ni la densité de verlan :
   récompenser la suite cohérente, fluide et le registre naturel, pénaliser
   répétition, argot plaqué et éventuelle recopie. Le
   [petit lot écrit à la main](lexical-preferences.seed.json) illustre la forme ;
   ce n’est ni un corpus prêt ni un modèle entraîné.
4. **Bidirectionnel en complément, pas à la place du GPT.** Un scoreur peut lire
   toute une proposition pour classer les suites d’un générateur causal. Il ne
   peut pas lire une fin inconnue quand on ne lui fournit que l’amorce. Remplir
   un trou avec du texte après fonctionne avec un autre type d’entrée : garder
   cet apprentissage auxiliaire séparé et le tester seulement si besoin.

## Audit lexical local (pas un test de génération)

Les comptes sont issus de JuL train et d’un sous-corpus rap comparateur, après
mise en minuscules. La liste est un échantillon de mots usuels de l’argot,
du verlan et du registre régional ; elle n’est ni représentative ni exclusive
à JuL. Les nombres de fragments font la moyenne des formes avec et sans
espace avant le mot.

| Groupe de sondes | BPE 1 024 | BPE 2 048 | BPE 4 096 |
|---|---:|---:|---:|
| Verlan | 3,23 | 2,86 | 2,50 |
| Argot | 2,73 | 2,00 | 1,73 |
| Groupe régional | 3,17 | 2,67 | 2,58 |
| Français courant | 3,29 | 2,79 | 2,42 |

Avec un espace avant le mot, « wesh » et « dégun » passent de deux tokens
à un à partir de 2 048. « Chelou » reste à trois même à 4 096. Sur JuL train,
on compte 314 « wesh », 77 « dégun », 11 « chelou » et 5 « reuf ». « Téma »
est absent de ce train dans cette orthographe : l’ajouter artificiellement
comme marqueur de JuL serait mal justifié. Les 79 titres de validation restent
réversibles avec les trois vocabulaires. Ces mesures ne démontrent ni un gain
de génération ni la cause des suites précédemment dégradées.

```bash
python scripts/audit_lexical_tokenization.py --data runs/marseille-variants/marseille --tokenizer runs/marseille-variants/marseille/tokenizer.json --other runs/marseille-variants/other_rap
```
