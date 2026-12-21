# Carnet des expériences de continuation

Le [rapport du pilote officiel](pilot/resultats.md) reste la référence pour
la question « rap FR → JuL ou JuL seul à budget égal ? ». Les essais ci-dessous
sont des diagnostics de validation ; ils n'étaient pas sélectionnés sur le
test officiel. Ils ne changent ni la configuration officielle ni la démo.

| Diagnostic | Conclusion | Reproduction |
|---|---|---|
| Fenêtres en début de morceau | Pas de gain de génération établi ; le mélange 25 % est maintenant reproductible | [Continuation](continuation.md) |
| Corpus Marseille | Pas de bénéfice observé sur ce mini-pilote régional apparié | [Marseille](marseille.md) |
| Capacité du GPT | Meilleure prédiction, mais pas de suite pertinente | [Capacité](capacity.md) |
| Masquer la perte sur l'amorce | Légère amélioration du diagnostic de sensibilité à l'amorce, pas en génération libre | [Débuts de ligne](line-continuation.md) |
| Apprendre une fin de ligne | Le modèle s'arrête, sans progrès de cohérence | [Fin de ligne](line-stop.md) |
| BPE 2 048 | Moins de fragments, meilleure prédiction, pas de meilleure suite | [BPE](bpe-2048.md) |
| Suites inventées supervisées | 12,5 % de synthétique : pas de gain sur les suites ; aucun renforcement | [Synthétique](synthetic-continuation.md) |
| Taille et budget sur GPU | 5 000 pas : S 2,206, M 1,950, L 1,789 bits/octet en validation ; le pilote était sous-entraîné, L commence à sur-apprendre | [Taille et budget](size-budget.md) |
| Rap FR puis JuL sur GPU (L) | Un passage sur le rap FR puis affinage : 1,325 bit/octet contre 1,747 pour le meilleur JuL seul ; une graine, intervalle à calculer | [Transfert](transfer.md) |
| Transfert L sur le test officiel | n-gramme 2,114 ; JuL seul 1,800 ; rap FR puis JuL 1,384 (-0,416 contre JuL seul, IC 95 % [-0,464 ; -0,371]) ; l'affinage JuL dégrade de 0,031 la prédiction mais rapproche le style | [Test du transfert](test-transfer.md) |

Les [priorités d'apprentissage](learning-priorities.md) distinguent
génération, préférences et scoreur bidirectionnel. Les commandes et
configurations expérimentales restent disponibles pour reproduction ; aucun
poids appris, corpus de paroles ou texte généré n'est suivi dans Git.
