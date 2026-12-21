# Rap FR puis JuL contre JuL seul, modèle L (GPU)

L'[étude taille et budget](size-budget.md) a montré que L (11 M de
paramètres) commence à apprendre JuL par cœur après 5 000 pas : environ
0,9 M de jetons d'entraînement ne suffisent plus à le nourrir. Le pilote
officiel concluait qu'un pré-entraînement sur le rap FR n'apportait rien, mais
il n'avait vu qu'environ 0,2 % des jetons de `broad_train`. Cette expérience
pose la question avec un vrai pré-entraînement : environ un passage complet
sur le rap FR, puis un affinage sur JuL, comparé au meilleur JuL seul que l'on
sait obtenir avec la même architecture. Validation uniquement, sans toucher au
test officiel ni à la démo.

## Protocole

- Mêmes données que le pilote : archive Kaggle d'empreinte `0aaf6297…`,
  manifeste d'empreinte `2b971ee3…`, 629 titres JuL en entraînement, 79 en
  validation (276 304 octets, 113 458 jetons).
- BPE octet de 1 024 entrées appris sur JuL train (`tokenizer_sha256`
  `8e38da5c…`), identique à l'étude taille.
- Modèle L : d_model 384, 6 têtes, 6 blocs, contexte 128, dropout 0,1.
  Configuration : [jul-L-transfer.yaml](../configs/jul-L-transfer.yaml).
- **Corpus large sans comptes éditoriaux.** Les textes dont l'artiste commence
  par « Genius » (surtout le compte de traductions françaises, dont le « ç »
  est perdu dans l'archive) sont des traductions de chansons étrangères ou des
  annotations. [filter_editorial.py](../scripts/filter_editorial.py) les
  retire : 1 288 titres de `broad_train` (98 472 gardés) et 140 de `broad_val`
  (10 944 gardés). Les fichiers JuL ne changent pas, le tokenizer reste donc
  valide.
- Une graine (11), une évaluation sur les 79 titres de validation toutes les
  250 mises à jour, précision mixte, GPU Colab T4.
- Bits/octet = perte de validation × 113 458 / 276 304 / ln 2.

| Bras | Recette |
|---|---|
| A matched | JuL seul, lots de 128 × 128, lr 6e-4, arrêt après 4 évaluations sans progrès |
| A finetune | depuis le meilleur point de A matched, lots de 8, lr 3e-4 |
| B pretrain | rap FR, lots de 128 × 128, lr 6e-4, 7 000 pas = 114,7 M jetons, environ 1,05 passage |
| B finetune | depuis le meilleur point de B pretrain, lots de 8, lr 3e-4 |

Le bras A donne à JuL seul sa meilleure chance : beaucoup plus de calcul que
l'étude taille, et un arrêt sur la validation.

## Résultats (une graine, validation)

| Bras | Meilleur pas / dernier pas | Bits/octet JuL au meilleur point | Durée T4 |
|---|---|---:|---:|
| Étude taille L (JuL seul, lots de 8, 5 000 pas) | 5 000 / 5 000 | 1,789 | 5 min |
| A matched | 750 / 1 750 | 1,765 | 17 min |
| A finetune | 3 750 / 4 750 | **1,747** | 4,5 min |
| B pretrain, aucun jeton JuL (point à 61 M jetons) | mesuré à part | 1,353 | |
| B pretrain | 7 000 / 7 000 | perte rap FR 2,353 nats/jeton | 104 min |
| B finetune | 250 / 1 250 | **1,325** | 1,2 min |

![Validation JuL en bits/octet, pré-entraînement sur le rap FR](figures/transfer.png)

Les valeurs pas à pas sont dans [transfer.json](transfer.json).

## Lecture

1. **Le pré-entraînement aide nettement.** B finetune obtient 1,325
   bit/octet contre 1,747 pour le meilleur JuL seul : environ 0,42 bit/octet
   de gain, plus de deux fois l'écart entre M et L dans l'étude taille.
   L'intervalle de confiance n'est pas encore calculé (bootstrap apparié par
   chanson à faire).
2. **Le rap FR seul bat déjà JuL seul.** Sans avoir vu un seul jeton de JuL,
   le modèle pré-entraîné atteint 1,353 bit/octet à mi-parcours. L'essentiel du
   gain vient d'apprendre le français et le rap ; entre ce point et B
   finetune, il ne reste que 0,03 bit/octet.
3. **JuL seul est saturé.** A matched atteint son meilleur point après environ
   14 passages sur JuL train, puis la validation remonte pendant que la perte
   d'entraînement continue de baisser (32 passages à l'arrêt). Donner plus de
   calcul à JuL seul ne comble donc pas l'écart : le budget de calcul de B est
   environ sept fois celui de A, mais A ne saurait pas l'utiliser.
4. **Le pré-entraînement n'était pas terminé.** La perte de validation sur le
   rap FR baisse encore au dernier pas (2,353 nats/jeton) ; un deuxième passage
   donnerait probablement un meilleur point de départ.
5. **L'affinage est trop brutal.** B finetune est à son meilleur dès le
   premier contrôle (250 pas) puis se dégrade : un taux de 3e-4 est trop fort
   pour 0,9 M de jetons. Il oublie aussi le rap FR : 2,805 nats/jeton après
   affinage contre 2,353 avant.
6. **Le pilote ne disait rien du pré-entraînement.** Son bras « rap FR puis
   JuL » n'avait vu qu'environ 0,2 % du corpus large ; avec un passage
   complet, la conclusion s'inverse.

Lecture qualitative des suites (deux amorces, une graine, un seul lecteur,
sans citation, voir [droits des données](data_rights.md)) : JuL seul en petits
lots produit des mots inventés ; A a un vocabulaire très marqué JuL mais boucle
et semble recopier des passages de l'entraînement ; B sans JuL écrit un
français correct dans un rap générique ; B finetune donne les phrases les plus
propres avec un ton JuL partiel, des répétitions et aucune cohérence au-delà
d'une ligne.

## Contrôle de fuite

- Aucun titre crédité à JuL dans le corpus rap FR utilisé.
- Six vers d'au moins 45 caractères par chanson de validation, soit 444 vers,
  ont été cherchés mot pour mot dans le corpus rap FR : 4 retrouvés, dans 2
  chansons sur 79, aucune chanson avec 4 vers ou plus. Ces reprises sont trop
  rares pour expliquer 0,4 bit/octet ; l'hypothèse d'une fuite est écartée.

## Limites

- Une seule graine et pas encore d'intervalle de confiance.
- Validation uniquement ; aucune décision n'a été prise sur le test officiel.
- Les bras n'ont pas le même budget de calcul (voir le point 3 de la lecture).
- Le taux d'affinage n'a pas été réglé : le chiffre de B finetune est
  probablement pessimiste.
- La lecture qualitative repose sur deux amorces et un lecteur.

## Points relevés pour la suite

- **Filtre des traductions dans le découpage commun.** Le filtre
  `TRANSLATION` existe dans [data.py](../src/julgpt/data.py) (ligne 149), mais
  le chemin du découpage commun, [shared_split.py](../src/julgpt/shared_split.py)
  (ligne 98), ne filtre que le genre et la langue. Les 1 288 textes éditoriaux
  entrent donc dans `broad_train` de tous les bras. Ici ils sont retirés par un
  script à part ; à discuter avant de modifier le découpage commun.
- La remarque « traductions » de l'[étude taille](size-budget.md) est
  confirmée.

## Prochaines expériences proposées

1. Bootstrap apparié par chanson, A finetune contre B finetune, et mesure de
   recopie des suites générées contre JuL train (processeur suffisant).
2. Affinage doux de B : lr 3e-5, évaluation toutes les 25 à 50 pas.
3. Un deuxième passage de pré-entraînement sur le rap FR.
4. Affinage d'un GPT-2 français existant,
   [asi/gpt-fr-cased-small](https://huggingface.co/asi/gpt-fr-cased-small),
   comme borne haute.

## Reproduire

Préparer `data/train-only` et le tokenizer comme dans
[la procédure](../docs/reproduce.md), puis sur GPU :

```bash
bash scripts/run_transfer.sh
```

Le script filtre le corpus large vers `data/transfer` puis lance les quatre
entraînements dans `runs/transfer`. Compter environ 2 h 10 sur T4, dont 1 h 45
pour le pré-entraînement ; la [fiche Colab](../docs/gpu-colab.md) explique
comment survivre aux coupures. Les poids restent dans `runs/`, ignoré par Git.

## Références

- Pré-entraînement puis adaptation au domaine :
  [Gururangan et al., 2020](https://arxiv.org/abs/2004.10964)
- Répéter les données jusqu'à environ 4 passages coûte peu :
  [Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)
- Oubli lors de l'affinage :
  [Kirkpatrick et al., 2017](https://arxiv.org/abs/1612.00796)
