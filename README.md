# smoke-detection-ulaval

Détection précoce des fumées de feux de forêt par apprentissage automatique — Projet ML.

**Problématique :** comment détecter automatiquement et rapidement les fumées de feux de forêt à partir d'images de caméras de surveillance, afin de faciliter une intervention précoce ?

**Principe :** image de caméra → réseau de neurones (« fumée » / « pas de fumée ») → alerte sur les situations à risque.

---

## Sommaire

- [Légende de suivi](#légende-de-suivi)
- [Vue d'ensemble](#vue-densemble)
- [Jeux de données et liens](#jeux-de-données-et-liens)
- [Avancement et résultats](#avancement-et-résultats)
- [Roadmap détaillée](#roadmap-détaillée)
  - [Phase 0 — Mise en place du projet](#phase-0--mise-en-place-du-projet)
  - [Phase 1 — Collecte et audit des données](#phase-1--collecte-et-audit-des-données)
  - [Phase 2 — Prétraitement et pipeline de données](#phase-2--prétraitement-et-pipeline-de-données)
  - [Phase 3 — Baseline (CNN simple)](#phase-3--baseline-cnn-simple)
  - [Phase 4 — Transfert d'apprentissage : modèles comparés](#phase-4--transfert-dapprentissage--modèles-comparés)
  - [Phase 5 — Évaluation et protocole équitable](#phase-5--évaluation-et-protocole-équitable)
  - [Phase 6 — Analyse des erreurs et explicabilité](#phase-6--analyse-des-erreurs-et-explicabilité)
  - [Phase 7 — Détection précoce sur séquences (FIgLib)](#phase-7--détection-précoce-sur-séquences-figlib)
  - [Phase 8 — Réduction des fausses alertes](#phase-8--réduction-des-fausses-alertes)
  - [Phase 9 — Robustesse (caméras jamais vues)](#phase-9--robustesse-caméras-jamais-vues)
  - [Phase 10 — Livrables](#phase-10--livrables)
- [Structure du dépôt](#structure-du-dépôt)
- [Installation](#installation)
- [Travail sur Kaggle](#travail-sur-kaggle)

---

## Légende de suivi

| Symbole | Statut |
|---|---|
| ⬜ | Pas fait |
| 🟡 | En cours |
| ✅ | Fait |

> Pour changer un statut, remplacer simplement le symbole en début de ligne.

---

## Vue d'ensemble

| Phase | Titre | Statut |
|---|---|---|
| 0 | Mise en place du projet | 🟡 |
| 1 | Collecte et audit des données | 🟡 |
| 2 | Prétraitement et pipeline de données | 🟡 |
| 3 | Baseline (CNN simple) | ✅ |
| 4 | Transfert d'apprentissage : modèles comparés | 🟡 |
| 5 | Évaluation et protocole équitable | 🟡 |
| 6 | Analyse des erreurs et explicabilité (Grad-CAM) | ✅ |
| 7 | Détection précoce sur séquences (FIgLib) | ✅ |
| 8 | Réduction des fausses alertes | ✅ |
| 9 | Robustesse (caméras jamais vues) | ✅ |
| 10 | Livrables : affiche A1 (LaTeX), figures, présentation orale (5 min) | 🟡 |

---

## Jeux de données et liens

| Jeu de données | Contenu | Usage | Lien | Licence vérifiée |
|---|---|---|---|---|
| **D-Fire** | 21 527 images (feu seul 1 164, fumée seule 5 867, feu + fumée 4 658, **aucun 9 838**), annotations YOLO | Entraînement principal | [github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset) · [page du projet](https://gaiasd.github.io/DFireDataset) | ⬜ (aucune licence indiquée sur la page du projet) |
| **FIgLib (HPWREN)** | Séquences de caméras fixes, ±40 min autour de l'éclosion, plus de 100 Go au total | Détection précoce, délai de détection | [Page FIgLib](https://www.hpwren.ucsd.edu/FIgLib/) · [Données](https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/index.html) · [Archives .tgz](https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/index.html) · [Labels (boîtes englobantes, CSV)](https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Miscellaneous/Labels/HPWREN-BB/CSV/index.html) | ⬜ ([conditions d'utilisation HPWREN](https://www.hpwren.ucsd.edu/cc.html) : citer https://www.hpwren.ucsd.edu/) |

Remarques :

- **D-Fire :** la catégorie « aucun » (9 838 images) contient des objets pouvant être confondus avec du feu ou de la fumée, ce qui est utile comme négatifs difficiles. Les liens de téléchargement des archives se trouvent sur la page GitHub. Ids de classe vérifiés : **0 = fumée, 1 = feu**.
- **FIgLib :** le jeu complet dépasse 100 Go. On travaillera sur un **sous-ensemble** de séquences (téléchargement séquence par séquence ou via les archives `.tgz`). Le nom de chaque séquence suit le format `YYYYMMDD_nomfeu_caméra`, et le nom de chaque image donne le décalage en secondes par rapport à l'apparition visible du panache (`+00000` = apparition), ce qui permet de calculer le délai de détection. Pour les négatifs d'évaluation, on utilisera les images d'avant l'éclosion.

---

## Avancement et résultats

### D-Fire : audit (`python -m src.audit_dfire`)

| Catégorie | Images | Part |
|---|---|---|
| Aucun (ni feu ni fumée) | 9 838 | 45,7 % |
| Fumée seule | 5 867 | 27,3 % |
| Fumée + feu | 4 658 | 21,6 % |
| Feu seul | 1 164 | 5,4 % |
| **Total** | **21 527** | |

- Dossiers : `D-Fire/train/images` (17 221) et `D-Fire/test/images` (4 306), chaque image a un fichier label.
- 0 image corrompue, 0 doublon exact.
- Résolutions très variées (3 366 tailles différentes ; 1280x720 : 9 167, 640x360 : 4 132, 480x360 : 748…) → redimensionnement obligatoire.
- Trois sources identifiables par le préfixe du nom de fichier : `WEB`, `AoF`, `PublicDataset`.

### D-Fire : constats importants pour le découpage

- **Pas d'information de caméra.** Le dossier `splits/` contient `dfire_train.txt` / `dfire_test.txt` (le split officiel 80 / 20) et des listes de vidéos (`video_test.txt`, `video_valid.txt`) qui ne correspondent pas aux images.
- **Le split officiel est propre :** pour chaque source, les numéros d'images du test forment un bloc contigu à la suite de ceux du train (`WEB` 0–9442 / 9443–11806, `AoF` 0–6722 / 6723–8383, `PublicDataset` 0–1054 / 1055–1335).
- **Images voisines quasi identiques dans `AoF`** (séquences vidéo) → un tirage aléatoire de la validation créerait une fuite.
- **Les numéros sont triés par catégorie** : prendre la fin de chaque source donnait une validation à 93,8 % de fumée (essai abandonné).

### Découpage retenu (`python -m src.prepare_dfire` → `data/metadata.csv`)

- **test :** split officiel de D-Fire (4 306 images).
- **val :** ≈ 15 % du train, en tranches contiguës de 100 images tirées au hasard par source, avec 10 images tampon retirées de chaque côté.
- **train :** le reste.
- Le tirage (seed) est choisi parmi 200 pour équilibrer la proportion de fumée entre train et val (uniquement avec les labels).

| Split | Sans fumée (0) | Fumée (1) | Total | % fumée |
|---|---|---|---|---|
| train | 7 233 | 6 918 | 14 151 | 48,9 % |
| val | 1 329 | 1 271 | 2 600 | 48,9 % |
| test | 2 225 | 2 081 | 4 306 | 48,3 % |

| Split | AoF | PublicDataset | WEB |
|---|---|---|---|
| train | 5 563 | 815 | 7 773 |
| val | 1 000 | 200 | 1 400 |
| test | 1 661 | 281 | 2 364 |

Colonnes de `data/metadata.csv` : `image_path`, `source`, `index`, `has_smoke`, `has_fire`, `official_split`, `split`, `label` (1 = fumée).

### Baseline : CNN simple (0,39 M paramètres, 224x224, sans poids pré-entraînés)

Entraînement sur Kaggle (GPU Tesla T4), 15 époques, lr 1e-3, seed 42, environ 100 s par époque (première époque : 373 s, lecture à froid des images).

| Évaluation | Seuil | Précision | Rappel | F1 | AP | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Validation (meilleure époque, 15) | 0,50 | 0,757 | 0,659 | 0,704 | 0,764 | | | | |
| **Test** | 0,50 | 0,776 | 0,797 | **0,786** | **0,836** | 1 745 | 480 | 422 | 1 659 |
| Test, seuil choisi sur la validation | 0,27 | 0,636 | 0,943 | 0,760 | 0,836 | 1 104 | 1 121 | 119 | 1 962 |

Constats :
- Le modèle apprend, mais **n'a pas convergé** : à l'époque 15 la loss d'entraînement et l'AP de validation progressent encore, et l'arrêt anticipé n'a pas joué.
- La validation fluctue beaucoup d'une époque à l'autre (F1 de 0,55 à 0,74) et reste plus basse que le test (AP 0,764 contre 0,836). Les deux ensembles ne sont pas directement comparables (la validation est tirée du train par tranches, le test est le split officiel).
- **Le seuil choisi sur la validation (0,27) se transpose mal au test** : il fait gagner du rappel (0,80 à 0,94) mais au prix de nombreuses fausses alertes (480 à 1 121). Le réglage du seuil sera traité proprement en Phase 8.
- 422 fumées manquées (FN) au seuil 0,5 : c'est l'erreur la plus coûteuse pour l'application.
- Le temps par époque est dominé par le chargement des images (2 workers) et non par le GPU.

---

### Comparaison des modèles : seed 42 (premier entraînement de chaque modèle)

> Résultats d'un seul entraînement par modèle. Voir plus bas la [comparaison sur 3 seeds](#comparaison-sur-3-seeds-42-1-2), qui nuance ces conclusions.

Mêmes données, mêmes splits, même seed. Les modèles pré-entraînés : lr 1e-3 (tête), 1e-4 (backbone), backbone gelé 1 époque, patience 4. Le CNN simple : lr 1e-3, 30 époques max, patience 6.

**Test, seuil 0,5**

| Modèle | Paramètres | Meilleure époque / arrêt | s / époque | AP val | Précision | Rappel | F1 | AP | FN | FP |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN simple (15 ép., non convergé) | 0,39 M | 15 / 15 | ~100 | 0,764 | 0,776 | 0,797 | 0,786 | 0,836 | 422 | 480 |
| CNN simple (30 ép.) | 0,39 M | 23 / 29 | ~72 | 0,793 | 0,821 | 0,831 | 0,826 | 0,880 | 352 | 376 |
| MobileNetV3 | 4,20 M | 7 / 11 | ~70 | 0,944 | 0,935 | 0,933 | 0,934 | 0,976 | 140 | 134 |
| ResNet50 | 23,5 M | 5 / 9 | ~82 | 0,915 | 0,945 | 0,930 | 0,938 | 0,979 | 146 | 112 |
| EfficientNet-B0 | 4,01 M | 8 / 12 | ~75 | 0,927 | 0,945 | 0,933 | 0,939 | 0,978 | 140 | 112 |

**Test, seuil choisi sur la validation (maximise le F1 en validation)**

| Modèle | Seuil | Précision | Rappel | F1 | FN | FP |
|---|---|---|---|---|---|---|
| CNN simple (30 ép.) | 0,38 | 0,763 | 0,904 | 0,828 | 199 | 583 |
| MobileNetV3 | 0,12 | 0,896 | 0,964 | 0,929 | 75 | 233 |
| ResNet50 | 0,20 | 0,910 | 0,961 | 0,935 | 81 | 197 |
| EfficientNet-B0 | 0,02 | 0,842 | 0,980 | 0,906 | 41 | 383 |

Constats :
- **Le pré-entraînement ImageNet est ce qui compte** : +10 points d'AP et +11 points de F1 par rapport au CNN simple, même avec 30 époques pour ce dernier.
- **Les trois modèles pré-entraînés sont à égalité** : AP test de 0,976 à 0,979 et F1 de 0,934 à 0,939. Avec un seul entraînement par modèle et une validation aussi bruitée, ces écarts ne sont pas interprétables. ResNet50 (23,5 M de paramètres) n'apporte rien de plus que MobileNetV3 ou EfficientNet-B0 (environ 4 M) : le bon compromis précision / taille est du côté des modèles légers.
- **Les trois modèles pré-entraînés surapprennent vite** : meilleure époque entre 5 et 8, puis la loss de validation remonte (jusqu'à 0,93 pour ResNet50) alors que la loss d'entraînement tombe sous 0,05.
- **Probabilités mal calibrées** : le seuil optimal en validation est très bas (0,02 à 0,20), et il se transpose de façon instable sur le test (EfficientNet-B0 à 0,02 : rappel 0,98 mais 383 fausses alertes). Le seuil et la calibration seront traités en Phase 8.
- **Mêmes erreurs ?** MobileNetV3 et EfficientNet-B0 manquent exactement le même nombre de fumées (140), ResNet50 en manque 146. Il existe peut-être un noyau d'images difficiles ou mal étiquetées communes à tous les modèles : à vérifier en Phase 6 en recoupant les `test_predictions.csv`.
- **Le test est plus facile que la validation pour tous les modèles** (par exemple AP 0,979 contre 0,915 pour ResNet50). Les valeurs absolues sur le test sont peut-être optimistes ; la comparaison entre modèles reste valable.
- **Limites de cette comparaison :** une seule seed (les écarts de moins d'1 point ne sont pas fiables) ; les hyperparamètres ne sont pas réglés modèle par modèle ; patience 6 pour le CNN simple contre 4 pour les autres.

---

### Comparaison sur 3 seeds (42, 1, 2)

Chaque modèle pré-entraîné a été ré-entraîné avec les seeds 1 et 2, avec exactement les mêmes réglages que la seed 42 (lr 1e-3 / 1e-4, gel 1 époque, 15 époques max, patience 4). Seuls changent l'initialisation de la tête, l'ordre des batchs et les augmentations tirées. Résultats dans `results/<modèle>_seed{42,1,2}/`.

**Test, seuil 0,5 : moyenne ± écart-type sur 3 entraînements**

| Modèle | AP val | Précision | Rappel | F1 | AP | AUC | FN | FP |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3 | 0,935 ± 0,008 | 0,921 ± 0,031 | 0,927 ± 0,006 | 0,924 ± 0,015 | 0,970 ± 0,008 | 0,975 ± 0,009 | 152 ± 13 | 167 ± 72 |
| ResNet50 | 0,924 ± 0,009 | 0,930 ± 0,026 | 0,936 ± 0,011 | 0,933 ± 0,017 | 0,976 ± 0,008 | 0,979 ± 0,006 | 134 ± 23 | 147 ± 59 |
| **EfficientNet-B0** | 0,912 ± 0,013 | **0,943 ± 0,004** | **0,941 ± 0,008** | **0,942 ± 0,002** | **0,978 ± 0,001** | **0,981 ± 0,001** | **123 ± 16** | **119 ± 10** |

**Détail par seed (test, seuil 0,5)**

| Modèle | Seed | Meilleure époque / arrêt | AP val | F1 | AP | FN | FP |
|---|---|---|---|---|---|---|---|
| MobileNetV3 | 42 | 7 / 11 | 0,944 | 0,934 | 0,976 | 140 | 134 |
| MobileNetV3 | 1 | **2 / 6** | 0,932 | 0,906 | 0,961 | 149 | 250 |
| MobileNetV3 | 2 | 7 / 11 | 0,929 | 0,931 | 0,974 | 166 | 117 |
| ResNet50 | 42 | 5 / 9 | 0,915 | 0,938 | 0,979 | 146 | 112 |
| ResNet50 | 1 | **2 / 6** | 0,926 | 0,914 | 0,966 | 148 | 216 |
| ResNet50 | 2 | 9 / 13 | 0,932 | 0,947 | 0,981 | 108 | 114 |
| EfficientNet-B0 | 42 | 8 / 12 | 0,927 | 0,939 | 0,978 | 140 | 112 |
| EfficientNet-B0 | 1 | 7 / 11 | 0,909 | 0,943 | 0,977 | 108 | 130 |
| EfficientNet-B0 | 2 | 10 / 14 | 0,901 | 0,943 | 0,979 | 122 | 115 |

**Test, seuil choisi sur la validation (moyenne ± écart-type)**

| Modèle | Seuil | F1 | FN | FP |
|---|---|---|---|---|
| MobileNetV3 | 0,22 ± 0,23 | 0,918 ± 0,012 | 96 ± 43 | 261 ± 29 |
| ResNet50 | 0,18 ± 0,13 | 0,922 ± 0,015 | 73 ± 15 | 266 ± 68 |
| EfficientNet-B0 | 0,09 ± 0,08 | 0,925 ± 0,017 | 54 ± 12 | 275 ± 93 |

**Ensembles (moyenne des probabilités des runs, test, seuil 0,5)** — calcul rapide à partir des `test_predictions.csv`, sans ré-entraînement :

| Ensemble | Précision | Rappel | F1 | AP | FN | FP |
|---|---|---|---|---|---|---|
| 3 × MobileNetV3 | 0,942 | 0,935 | 0,938 | 0,974 | 136 | 120 |
| 3 × ResNet50 | 0,947 | 0,944 | 0,945 | 0,980 | 117 | 111 |
| 3 × EfficientNet-B0 | 0,946 | 0,947 | 0,947 | 0,981 | 110 | 112 |
| 9 runs (3 modèles × 3 seeds) | 0,950 | 0,950 | **0,950** | 0,980 | 104 | 104 |

Constats :
- **EfficientNet-B0 est le plus fiable** : meilleur en moyenne, et surtout **très stable** (écart-type du F1 de 0,002, contre 0,015 à 0,017 pour les deux autres). Avec 4 M de paramètres, c'est le meilleur choix actuel.
- **MobileNetV3 et ResNet50 ont un « mauvais tirage » (seed 1)** : arrêt anticipé à l'époque 6 avec une meilleure époque à 2, et un test nettement moins bon (F1 0,906 et 0,914, environ deux fois plus de fausses alertes). La cause est l'**arrêt anticipé sur une validation bruitée** : avec patience 4, quelques époques de validation défavorables suffisent à stopper l'entraînement trop tôt. Une patience plus grande, ou un critère lissé, rendrait ces modèles plus stables.
- **L'AP de validation ne prédit pas bien le test.** EfficientNet-B0 a l'AP de validation la plus basse (0,912) mais le meilleur test ; pour MobileNetV3 seed 1, une AP de validation correcte (0,932) correspond au moins bon test. Ça confirme que la validation (tranches contiguës tirées du train) est bruitée et assez différente du test : choisir un modèle ou un seuil uniquement sur elle est risqué.
- **Les écarts vus en seed 42 n'étaient pas interprétables**, comme on le soupçonnait : l'écart entre modèles (moins d'1 point d'AP) est du même ordre que l'écart d'une seed à l'autre pour MobileNetV3 et ResNet50.
- **Le seuil choisi sur la validation reste instable** (0,02 à 0,48 selon la seed) : il fait toujours gagner du rappel au prix de fausses alertes, et le F1 baisse en moyenne. Confirme qu'il faudra calibrer les probabilités en Phase 8.
- **Moyenner plusieurs modèles aide** : l'ensemble de 3 seeds d'un même modèle gagne environ 0,5 à 1,5 point de F1 par rapport à la moyenne d'un run seul, et l'ensemble des 9 runs atteint F1 0,950 (104 FN, 104 FP). Le gain reste modeste face à un coût d'inférence multiplié par 3 ou 9 : à garder comme piste, pas comme priorité.
- **Noyau d'erreurs communes** (préparation de la Phase 6) : sur le test, **27 fumées sont manquées par les 9 runs** et 38 images sans fumée sont fausses alertes pour les 9 runs ; 105 fumées sont manquées par au moins 5 runs sur 9. Ces ~65 images systématiquement ratées sont les premières à regarder (labels douteux ? fumée minuscule ? nuage ou brume ?).


### Phase 6 — Analyse des erreurs, explicabilité et expériences de correction

#### Objectif

L'objectif de cette phase est d'analyser les erreurs des modèles de détection de fumée, de comprendre les difficultés rencontrées et d'évaluer des stratégies de correction.

Les travaux ont été organisés en trois parties :

1. Analyse des faux positifs, des faux négatifs et des négatifs difficiles.
2. Étude de l'explicabilité des prédictions avec Grad-CAM.
3. Expériences de correction par pondération des négatifs difficiles et comparaison des performances.

---

#### 1. Analyse des erreurs

L'analyse a été réalisée à partir des prédictions des modèles entraînés sur D-Fire.

Deux catégories d'erreurs ont été étudiées :

- **Faux positifs (FP)** : images sans fumée classées comme contenant de la fumée. Ces erreurs peuvent provoquer des fausses alertes.
- **Faux négatifs (FN)** : images contenant de la fumée classées comme négatives. Ces erreurs correspondent à des fumées non détectées.

Une analyse des erreurs communes aux neuf exécutions (trois architectures et trois graines aléatoires) a également été réalisée.

**Résultats de l'analyse des erreurs communes :**

- 27 images contenant de la fumée sont manquées par les neuf exécutions.
- 38 images sans fumée sont classées comme positives par les neuf exécutions.
- 105 images contenant de la fumée sont manquées par au moins cinq exécutions sur neuf.

Ces résultats montrent que certaines images restent difficiles à classifier, même avec des architectures et des initialisations différentes.

#### 2. Analyse des négatifs difficiles

Les négatifs difficiles (*hard negatives*) sont des images sans fumée qui présentent des caractéristiques visuelles pouvant être confondues avec celle-ci.

Les principales situations étudiées comprennent :

- Les nuages et la brume.
- La poussière et les zones de faible visibilité.
- Les variations de luminosité et les paysages difficiles à interpréter.
- Certaines images contenant du feu sans fumée.

Ces images peuvent contribuer aux faux positifs et constituent des exemples intéressants pour améliorer l'apprentissage.

L'analyse a également mis en évidence la nécessité de vérifier certaines annotations, notamment lorsque le contenu visuel paraît ambigu.

#### 3. Explicabilité avec Grad-CAM

La méthode **Grad-CAM (Gradient-weighted Class Activation Mapping)** a été utilisée pour visualiser les régions des images qui influencent les prédictions des réseaux de neurones.

Trois architectures ont été étudiées :

- EfficientNet-B0
- MobileNetV3
- ResNet50

Une comparaison des cartes Grad-CAM a été effectuée sur quatre images difficiles du jeu de test :

| Image | Étiquette réelle | Type d'erreur |
|---|---|---|
| `WEB11524.jpg` | Sans fumée, avec feu | Faux positif |
| `WEB11742.jpg` | Sans fumée, avec feu | Faux positif |
| `AoF08117.jpg` | Avec fumée, sans feu | Faux négatif |
| `AoF08119.jpg` | Avec fumée, sans feu | Faux négatif |

Les trois architectures ont commis les mêmes erreurs sur ces quatre images.

**Observations :**

- Certaines régions du ciel, du paysage ou proches des zones visuellement associées à la fumée contribuent aux prédictions.
- Les images contenant du feu sans fumée peuvent entraîner des confusions.
- Certaines fumées restent difficiles à détecter malgré l'utilisation de modèles pré-entraînés.
- Les cartes Grad-CAM permettent d'explorer le comportement des modèles, mais ne suffisent pas à démontrer l'existence d'un biais ou d'un raccourci appris.

Cette analyse souligne l'intérêt d'examiner conjointement les prédictions, les annotations et les régions mises en évidence par Grad-CAM.

#### 4. Expériences de correction

Deux expériences de réentraînement ont été réalisées avec **EfficientNet-B0**, choisi comme architecture de référence.

L'objectif était de réduire les erreurs en accordant davantage d'importance aux images négatives difficiles pendant l'entraînement.

**Expérience 1 — Hard Negatives x2**

Une première expérience a été réalisée en augmentant le poids d'échantillonnage des négatifs difficiles par un facteur 2.

Cette stratégie vise à exposer plus fréquemment le modèle à des images négatives difficiles pendant l'entraînement.

**Expérience 2 — Hard Negatives x3**

Une deuxième expérience a été réalisée avec une sélection ciblée de 38 images négatives difficiles, annotées sans fumée et sans feu.

Un poids d'échantillonnage de 3 a été appliqué à ces images afin d'augmenter leur fréquence de sélection pendant l'entraînement.

Les deux modèles réentraînés ont été évalués sur le même ensemble de test de **4 306 images**, avec un seuil de classification de **0,5**.

#### 5. Comparaison finale des performances

Les performances des deux expériences ont été comparées au modèle EfficientNet-B0 initial (seed 42).

**Résultats sur le jeu de test (4 306 images, seuil 0,5)**

| Modèle | TN | FP | FN | TP | Précision | Rappel | F1-score |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 initial | 2 113 | **112** | 140 | 1 941 | **0,9454** | 0,9327 | 0,9390 |
| Hard Negatives x2 | 2 111 | 114 | 123 | 1 958 | 0,9450 | 0,9409 | **0,9429** |
| Hard Negatives x3 | 2 096 | 129 | **121** | **1 960** | 0,9382 | **0,9419** | 0,9400 |

**Interprétation :**

- Le modèle initial obtient le plus faible nombre de faux positifs, avec 112 fausses alertes.
- L'expérience x2 améliore le F1-score de 0,9390 à 0,9429 et réduit les faux négatifs de 140 à 123.
- L'expérience x3 obtient le meilleur rappel, avec 121 faux négatifs contre 140 pour le modèle initial.
- Les deux expériences améliorent la détection des fumées, mais augmentent le nombre de faux positifs.

Le modèle x2 présente le meilleur compromis global parmi les trois modèles selon le F1-score.

Le modèle x3 détecte davantage de fumées, mais produit également davantage de fausses alertes.

Ces comparaisons concernent les exécutions évaluées et ne permettent pas, à elles seules, de conclure à une amélioration statistiquement significative.

#### 6. Analyse des erreurs par source

Les erreurs du modèle Hard Negatives x3 ont également été analysées selon les trois sources du jeu de données D-Fire.

| Source | Nombre d'images | Faux positifs | Faux négatifs |
|---|---:|---:|---:|
| AoF | 1 661 | 41 | 70 |
| PublicDataset | 281 | 10 | 8 |
| WEB | 2 364 | 78 | 43 |
| **Total** | **4 306** | **129** | **121** |

**Observations :**

- La source WEB présente le plus grand nombre de faux positifs en valeur absolue.
- La source AoF présente le plus grand nombre de faux négatifs en valeur absolue.
- PublicDataset contient moins d'erreurs en nombre absolu, mais représente également une portion plus petite du jeu de test.

Ces résultats montrent que les erreurs ne sont pas réparties uniformément entre les sources. Leur interprétation doit tenir compte du nombre d'images et de la répartition des classes dans chaque source.

#### 7. Discussion et limites

Les expériences de correction ont permis de réduire les faux négatifs, ce qui représente un résultat intéressant pour la détection précoce des fumées de feux de forêt.

Cependant, les stratégies testées n'ont pas permis de réduire les faux positifs au seuil de 0,5.

Plusieurs limites doivent être prises en considération :

- Certaines images et annotations peuvent être ambiguës.
- Les cartes Grad-CAM fournissent une visualisation indicative et non une explication causale complète.
- Les résultats des expériences de correction ne sont pas accompagnés d'une évaluation de variabilité sur plusieurs graines aléatoires.
- Les performances ont été comparées à un seuil fixe de 0,5, sans optimisation spécifique du seuil pour chaque modèle.
- Les résultats sur D-Fire ne garantissent pas une généralisation à de nouvelles caméras ou à des séquences réelles.

#### 8. Conclusion de la phase 6

Cette phase a permis d'approfondir la compréhension des erreurs des modèles et d'étudier des stratégies de correction ciblées.

Les principaux résultats sont les suivants :

- L'analyse des erreurs a identifié des images particulièrement difficiles pour les différentes architectures.
- Grad-CAM a permis de comparer les régions influençant les prédictions d'EfficientNet-B0, MobileNetV3 et ResNet50.
- La pondération x2 a obtenu le meilleur F1-score parmi les trois versions d'EfficientNet-B0 évaluées.
- La pondération x3 a obtenu le meilleur rappel, mais avec une augmentation des faux positifs.
- Les expériences mettent en évidence un compromis entre la détection des fumées et la limitation des fausses alertes.

Les travaux futurs pourront porter sur la vérification des annotations ambiguës, l'ajustement du seuil de décision et la réduction des fausses alertes, notamment dans le cadre de la Phase 8.

#### 9. Notebooks et résultats associés

**Notebooks de la phase 6 :**

- `phase6_analyse_erreurs.ipynb` : analyse des erreurs, négatifs difficiles et Grad-CAM.
- `phase6_experience_correction.ipynb` : première expérience avec pondération x2.
- `phase6_experience_correction_2.ipynb` : deuxième expérience avec pondération x3 et comparaison finale.

**Fichiers de résultats :**

- `comparaison_finale_phase6.csv` : comparaison des performances des trois modèles.
- `test_metrics_hardneg_x3.csv` : métriques de l'expérience x3.
- `test_errors_by_source_hardneg_x3.csv` : erreurs de l'expérience x3 selon la source.
- `comparaison_gradcam_3_modeles.png` : comparaison visuelle des cartes Grad-CAM.
- `comparaison_predictions.csv` : prédictions sur les quatre images analysées.

Les données volumineuses et les checkpoints des modèles sont conservés séparément du dépôt GitHub.

---

### Phase 9 — Robustesse (caméras jamais vues et test inter-jeux)

#### 1. Objectif et protocole

Comme D-Fire ne contient pas d'identifiant de caméra, la généralisation à des **caméras et sites absents de l'entraînement** a été évaluée sur **FIgLib (HPWREN)** : **150 séquences** couvrant **84 caméras uniques** et **30 sites** (**11 733 images** : 5 803 avant l'éclosion `offset < 0` → label `0` ; 5 930 après `offset >= 0` → label `1`).

Les travaux s'articulent autour de trois volets (`src/phase9_robustness.py`, `notebooks/phase9_robustness.ipynb`) :

1. **Test inter-jeux de données (D-Fire → FIgLib)** pour les 10 runs entraînés sur D-Fire (`simple_cnn` seed 42, et `mobilenet_v3`, `resnet50`, `efficientnet_b0` sur les 3 seeds `42`, `1`, `2`), avec mesure de la dégradation ($\Delta\text{AP}$, $\Delta\text{F1}$, $\Delta\text{AUC}$) par rapport au test D-Fire.
2. **Analyse par caméra jamais vue et split intra-FIgLib par site** (21 sites pour l'entraînement/validation vs **9 sites jamais vus** en test : `mg`, `ml`, `mpo`, `rm`, `sdsc`, `stgo`, `syp`, `wc`, `wilson`), afin de séparer le **décalage de domaine** D-Fire → FIgLib de la **généralisation entre caméras**.
3. **Analyse des limites** selon le type de capteur (`mobo-c`, `mobo-m`, `iqeye`, `mobo`), la luminosité, l'heure locale, le contraste (brume/nuages) et l'âge du panache.

#### 2. Dégradation inter-jeux : D-Fire (test classique) vs FIgLib (caméras jamais vues)

**Moyenne ± écart-type par architecture (seuil 0,5 sur FIgLib, 11 733 images) :**

| Architecture | AP D-Fire | AP FIgLib | $\Delta$ AP | F1 D-Fire | F1 FIgLib | $\Delta$ F1 | Précision FIgLib | Rappel FIgLib | Temps/img (MPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Simple CNN (1 seed) | 0,880 | 0,498 | -0,382 | 0,826 | 0,566 | -0,260 | 0,496 | 0,658 | 1,60 ms |
| MobileNetV3 (3 seeds) | 0,970 ± 0,008 | 0,597 ± 0,025 | -0,374 | 0,924 ± 0,015 | 0,501 ± 0,082 | -0,423 | 0,555 | 0,471 | 0,95 ms |
| ResNet50 (3 seeds) | 0,976 ± 0,008 | **0,610 ± 0,016** | **-0,365** | 0,933 ± 0,017 | 0,487 ± 0,048 | -0,446 | 0,582 | 0,429 | 2,64 ms |
| EfficientNet-B0 (3 seeds) | 0,978 ± 0,001 | 0,607 ± 0,011 | -0,372 | 0,942 ± 0,002 | 0,464 ± 0,043 | -0,478 | 0,558 | 0,402 | 1,41 ms |

Constats :
- **Forte dégradation inter-jeux (~37 points d'AP)** : les trois architectures pré-entraînées passent d'environ **0,970–0,978** d'AP sur D-Fire à **0,597–0,610** sur FIgLib (contre une base aléatoire à 0,505). Le Simple CNN tombe à **0,498** d'AP (niveau aléatoire) : son F1 de 0,566 au seuil 0,5 vient uniquement du fait qu'il déclenche des fausses alertes sur **68,3 %** des images avant éclosion.
- **Seuil mal calibré entre domaines** : sur `efficientnet_b0_seed42`, utiliser le seuil choisi sur la validation D-Fire (`0,0183`) au lieu de `0,5` fait passer le rappel FIgLib de 0,350 à 0,814 et le F1 de 0,426 à **0,631**, au prix de plus de fausses alertes (d'où la règle de persistance de la Phase 8).
- **ResNet50 et MobileNetV3 résistent légèrement mieux au transfert brut** que EfficientNet-B0 au seuil fixe `0,5`, mais avec une variabilité inter-seeds marquée.

#### 3. Robustesse par caméra et séparation *domain shift* vs *caméras jamais vues*

Sur les **84 caméras FIgLib** évaluées avec `efficientnet_b0_seed42` (seuil 0,5), les performances varient fortement d'un site à l'autre : **F1 moyen = 0,261 ± 0,286** (médiane 0,120, min 0,000, max 0,822 ; taux moyen de FP avant éclosion = 22,6 %, rappel moyen = 28,7 %).

Pour isoler la part due au changement de jeu de données (D-Fire → FIgLib) de celle due aux nouvelles caméras, `efficientnet_b0_seed42` a été fine-tuné 4 époques sur **21 sites FIgLib** (6 675 images) et évalué sur **9 sites totalement absents de l'entraînement** (3 328 images, 43 séquences) :

| Régime d'évaluation (EfficientNet-B0 seed 42, seuil 0,5) | AP | AUC | F1 | Précision | Rappel |
|---|---:|---:|---:|---:|---:|
| D-Fire (test classique, référence) | 0,978 | 0,981 | 0,939 | 0,945 | 0,933 |
| D-Fire → FIgLib sans adaptation (9 sites jamais vus) | 0,633 | 0,584 | 0,487 | 0,569 | 0,426 |
| FIgLib fine-tuné (21 sites) → séquences inédites sur **sites vus** | 0,732 | 0,669 | 0,596 | 0,674 | 0,535 |
| FIgLib fine-tuné (21 sites) → **9 sites jamais vus** | **0,732** | **0,698** | **0,652** | 0,619 | 0,688 |

Un court fine-tuning sur FIgLib fait gagner **+9,8 points d'AP** et **+16,4 points de F1** sur les 9 sites jamais vus, et **aucune dégradation d'AP n'est observée entre sites vus (0,732) et sites jamais vus (0,732)**. La perte par rapport à D-Fire provient donc principalement du **décalage de domaine** entre jeux de données, et non d'un surapprentissage au décor d'une caméra précise.

#### 4. Limites identifiées (`results/phase9/figlib_by_conditions.csv`)

- **Qualité et type de caméra** : les modèles entraînés sur des images RGB (D-Fire) perdent presque toute sensibilité sur les caméras monochromes **`mobo-m`** (10 séquences, 837 images : rappel **0,048** pour EfficientNet-B0 s42 et **0,034** pour ResNet50 s42 au seuil 0,5) ainsi que sur **`iqeye`** (3 séquences : AP 0,471–0,532).
- **Heure de la journée et luminosité** : la **matinée (05h–11h)** est la tranche la plus difficile (**AP = 0,398** pour EfficientNet-B0 s42, contre **0,639** entre 11h et 17h) à cause de la brume matinale et du soleil bas. La **nuit (21h–05h)** ou les scènes sombres (`luma < 60`) produisent quasi zéro fausse alerte (`fp_rate = 0,000`), mais un rappel très faible au seuil 0,5 (**0,086** la nuit), le modèle ne reconnaissant pas la texture de fumée dans l'obscurité même en présence de lueurs de feu.
- **Conditions météo et visuelles (nuages, brume, saletés sur l'optique)** : avant éclosion (`offset < 0`), `efficientnet_b0_seed42` déclenche **30,0 %** de faux positifs (48,0 % pour ResNet50 s42), surtout sous contraste moyen (`38,2 %`) en présence de cumulus bas, de brume d'horizon ou de taches sur le dôme de la caméra (`error_examples_figlib.png`).
- **Taille précoce du panache** : dans FIgLib (caméras grand angle en montagne), le rappel d'EfficientNet-B0 s42 passe de **29,5 %** dans les 5 premières minutes (`0–300s`) à **36,5 %** après 15 minutes (`> 900s`) ; la fumée naissante reste très petite face aux gros plans de D-Fire.

**Fichiers produits (`notebooks/phase9_robustness.ipynb`, `src/phase9_robustness.py`, `results/phase9/`) :**
- `dfire_vs_figlib_runs.csv`, `dfire_vs_figlib_summary.csv`, `figlib_by_camera.csv`, `figlib_by_conditions.csv`, `phase9_summary.json`, `unseen_sites_experiment.json`
- `dfire_vs_figlib_comparison.png`, `figlib_pr_and_confusion.png`, `performance_by_camera.png`, `limits_analysis.png`, `error_examples_figlib.png`, `unseen_sites_comparison.png`

---

### Limites connues

- D-Fire ne permet pas de tester sur des **caméras jamais vues** (pas d'identifiant de caméra) : cette exigence a été traitée en Phase 9 avec FIgLib (test inter-jeux sur 84 caméras et split strict par site).
- 470 images du train (≈ 2,7 %) ont été retirées comme tampon autour des tranches de validation.

---

## Roadmap détaillée

### Phase 0 — Mise en place du projet

- ✅ Création du dépôt Git et du `.gitignore` (données, checkpoints exclus)
- ✅ `requirements.txt` initial (torch, torchvision, scikit-learn, pandas, grad-cam…)
- ✅ Squelette de `src/` (`data.py`, `models.py`, `train.py`, `evaluate.py`)
- ✅ Environnement virtuel `.venv` créé et dépendances installées
- ✅ Workflow Kaggle en place : dataset privé `dfire-320` partagé, dépôt cloné via un secret `GITHUB_TOKEN` (voir [Travail sur Kaggle](#travail-sur-kaggle))
- ✅ Script d'audit D-Fire `src/audit_dfire.py`
- ✅ Script d'indexation D-Fire `src/prepare_dfire.py` (génère `data/metadata.csv` avec les splits train / val / test)
- ⬜ Documenter l'environnement (version Python, GPU/CPU, instructions d'installation)
- ⬜ Définir la structure finale du dépôt (`data/`, `notebooks/`, `configs/`, `results/`, `reports/`)
- ⬜ Fixer les graines aléatoires (seed) et centraliser la configuration (fichier `config` ou YAML)

### Phase 1 — Collecte et audit des données

- 🟡 **D-Fire** (21 527 images feu/fumée annotées — entraînement principal)
  - ✅ Télécharger et placer dans `data/raw/dfire_full/`
  - ✅ Vérifier la correspondance exacte des classes (**0 = fumée, 1 = feu**)
  - ⬜ Vérifier la licence
  - ✅ Statistiques : nombre d'images, répartition fumée / pas de fumée, résolutions, doublons (voir [Avancement et résultats](#avancement-et-résultats))
- ⬜ **Kaggle smoke / no smoke** (prototypage rapide)
  - ⬜ Télécharger, vérifier la licence et la qualité des labels
- ⬜ **FIgLib (HPWREN)** (séquences de caméras fixes avec heure d'éclosion)
  - ⬜ Télécharger, vérifier la licence
  - ⬜ Extraire les métadonnées : caméra, séquence, heure d'éclosion
- ⬜ **Négatifs difficiles** (nuages, brume, poussière, soleil bas)
  - ⬜ Identifier / collecter des sources d'images de ce type
  - ⬜ Les étiqueter ou les taguer pour pouvoir les évaluer séparément
- 🟡 Contrôle qualité
  - ✅ D-Fire : 0 image corrompue, 0 doublon exact
  - ⬜ Quasi-doublons (images voisines très semblables), labels douteux, autres jeux de données
- ⬜ Rédiger un tableau récapitulatif des jeux de données et licences (dans `docs/` ou ce README)

### Phase 2 — Prétraitement et pipeline de données

- ✅ **Découpage train / val / test sans fuite (D-Fire)**
  - ✅ Pas d'information de caméra dans D-Fire → découpage par blocs de numéros d'images contigus (voir [Avancement et résultats](#avancement-et-résultats))
  - ✅ Test = split officiel de D-Fire ; validation = tranches contiguës de 100 images avec images tampon
  - ✅ Splits figés dans `data/metadata.csv`
  - ⬜ Découpage par caméra / séquence pour FIgLib (la caméra est dans le nom de séquence)
- 🟡 Nettoyage des données (D-Fire : rien à retirer ; autres jeux de données à faire)
- ✅ Redimensionnement (`src/resize_dfire.py`, petit côté = 320 px, archive pour Kaggle) et normalisation ImageNet
- ✅ Augmentation de données (recadrage, flip, luminosité / contraste, flou léger) appliquée au train uniquement
- ✅ `src/data.py` : `Dataset` et `DataLoader` PyTorch lisant `metadata.csv`
- ✅ Gestion du déséquilibre de classes (`pos_weight` ≈ 1,05 : classes quasi équilibrées)
- ✅ Tests rapides du pipeline : chargement des images et des étiquettes vérifié, batch de dimensions (8, 3, 224, 224) visualisé.
- ✅ Visualisation et comparaison des images originales et augmentées : les transformations fonctionnent correctement dans les exemples examinés.
- ⚠️ Point à surveiller : certains recadrages et changements de luminosité peuvent rendre la fumée moins visible, notamment dans les images nocturnes.

### Phase 3 — Baseline (CNN simple)

- ✅ Implémenter un CNN simple dans `src/models.py` (0,39 M paramètres)
- ✅ Boucle d'entraînement dans `src/train.py` (loss, AdamW, scheduler cosinus, précision mixte, early stopping, meilleur checkpoint)
- ✅ Journalisation des métriques (`history.csv`, `metrics.json`, `test_predictions.csv`)
- ✅ Entraîner et évaluer la baseline → **référence à battre : AP test 0,880, F1 test 0,826** (30 époques ; 15 époques : 0,836 / 0,786) (voir [Avancement et résultats](#avancement-et-résultats))
- ⬜ *(Optionnel, plus utile : le code est déjà validé de bout en bout sur D-Fire)* Prototypage sur Kaggle smoke / no smoke

### Phase 4 — Transfert d'apprentissage : modèles comparés

Poids ImageNet, puis fine-tuning partiel (backbone gelé → dégel progressif des dernières couches).

> ViT / Swin **abandonnés** (recommandation de la prof : entraînement trop gourmand en GPU, > 24 Go de VRAM). La comparaison des 4 réseaux plus légers suffit.

- ✅ **MobileNetV3** (léger, déploiement embarqué) : AP test 0,970 ± 0,008, F1 test 0,924 ± 0,015 sur 3 seeds (voir [Avancement et résultats](#avancement-et-résultats))
- ✅ **ResNet50** (référence classique) : AP test 0,976 ± 0,008, F1 test 0,933 ± 0,017
- ✅ **EfficientNet-B0** (compromis précision / taille) : AP test 0,978 ± 0,001, F1 test 0,942 ± 0,002 → **meilleur et plus stable**
- ⬜ *(Optionnel)* **EfficientNet-B3**
- 🟡 Stratégie de fine-tuning : learning rate différencié (`--lr-backbone`) et gel initial (`--freeze-epochs`) implémentés ; dégel progressif par couches à décider
- ⬜ Petite recherche d'hyperparamètres (learning rate, batch size, augmentation), identique pour tous les modèles
- ✅ Mesurer taille, nombre de paramètres et temps d'inférence de chaque modèle (paramètres ✅ ; temps d'inférence MPS mesuré en Phase 9 : `0,95 ms/img` MobileNetV3, `1,41 ms/img` EfficientNet-B0, `2,64 ms/img` ResNet50, `1,60 ms/img` Simple CNN)

### Phase 5 — Évaluation et protocole équitable

- 🟡 Même données, mêmes splits, mêmes seeds et même protocole pour tous les modèles (✅ pour les 3 modèles pré-entraînés, seeds 42 / 1 / 2 ; le CNN simple n'a que la seed 42 et une patience de 6)
- ✅ Métriques dans `src/evaluate.py` : précision, rappel, F1-score, AP, AUC
- ✅ Matrice de confusion
- ✅ Courbe précision-rappel (et AP)
- ✅ Plusieurs seeds et moyenne ± écart-type pour juger si les écarts entre modèles sont significatifs (seeds 42, 1, 2 ; voir [comparaison sur 3 seeds](#comparaison-sur-3-seeds-42-1-2))
- ⬜ *(À envisager)* Arrêt anticipé moins sensible au bruit de la validation (patience plus grande ou critère lissé) : 2 runs sur 9 se sont arrêtés à l'époque 6
- ✅ Tableau comparatif des modèles (moyenne ± écart-type sur 3 seeds dans [Avancement et résultats](#avancement-et-résultats) + vitesse d'inférence en Phase 9)

### Phase 6 — Analyse des erreurs et explicabilité

- ✅ Analyse des faux positifs et faux négatifs sur D-Fire.
- ✅ Étude des erreurs communes aux 9 exécutions.
- ✅ Analyse des négatifs difficiles : nuages, brume, poussière et soleil bas.
- ✅ Analyse Grad-CAM sur EfficientNet-B0, MobileNetV3 et ResNet50.
- ✅ Comparaison des cartes Grad-CAM sur 2 faux positifs et 2 faux négatifs.
- ✅ Identification de difficultés potentielles liées au contexte visuel et aux annotations ambiguës.
- ✅ Première expérience de correction par pondération des négatifs difficiles (x2).
- ✅ Deuxième expérience de correction avec 38 négatifs difficiles ciblés (x3).
- ✅ Évaluation des expériences sur les 4 306 images du test.
- ✅ Comparaison finale des trois modèles.

### Phase 7 — Détection précoce sur séquences (FIgLib)

- ✅ Définir le protocole : à partir de l'heure d'éclosion, appliquer le modèle image par image sur la séquence
- ✅ Mesurer le **délai de détection** (temps entre l'éclosion et la première alerte)
- ✅ Estimer la **plus petite fumée repérable** (taille / proportion de l'image)
- ✅ Comparer les modèles sur ces métriques de précocité
- ✅ Visualiser quelques séquences (score du modèle au cours du temps)

### Phase 8 — Réduction des fausses alertes

- ✅ Réglage du seuil de décision (compromis précision / rappel via la courbe PR)
- ✅ **Règle de persistance** : alerte après N images positives consécutives
- ✅ Étudier l'effet de N sur le nombre de fausses alertes **et** sur le délai de détection
- ✅ Mesurer le taux de fausses alertes (par jour / par caméra) sur des séquences sans feu

### Phase 9 — Robustesse (caméras jamais vues)

- ✅ Test sur des caméras / sites absents de l'entraînement (84 caméras / 30 sites FIgLib + split intra-FIgLib 21 sites train/val vs 9 sites jamais vus)
- ✅ Mesurer la dégradation de performance par rapport au test classique (D-Fire vs FIgLib pour les 10 runs + décomposition domain shift vs sites jamais vus)
- ✅ Test inter-jeux de données (entraîner sur D-Fire, tester sur FIgLib : `src/phase9_robustness.py`, `notebooks/phase9_robustness.ipynb`)
- ✅ Discuter des limites (type de caméra `mobo-c`/`mobo-m`/`iqeye`, heure de la journée, luminosité, contraste/brume, âge du panache)

### Phase 10 — Livrables

*(Consignes mises à jour : évaluation sur **affiche A1 + présentation orale de 5 minutes**, sans rapport écrit ni PowerPoint.)*

- 🟡 Nettoyage du code, docstrings, scripts reproductibles (`src/phase9_robustness.py`, `src/generate_poster_figures.py`, `affiche/figures.py`)
- ✅ README mis à jour : installation, utilisation, résultats complets (Phases 0 à 9)
- ✅ Affiche finale réalisée en **LaTeX** au format **A1 portrait** à partir du modèle fourni par la professeure (`affiche/affiche.tex` → `affiche/affiche.pdf`, figures 300 DPI générées par `python affiche/figures.py` → `affiche/fig/`, compilation via `latexmk -pdf affiche.tex`)
- ✅ *(Version préliminaire)* Figures 300 DPI (`python -m src.generate_poster_figures` → `results/poster_figures/`) et maquette initiale sur Google Slides ([voir la maquette Google Slides](https://docs.google.com/presentation/d/1GrqCm1KInXu0wiCCiPZfKIERuZBEwaOTSXCraLZiAdk/edit#slide=id.p)) avec trame orale 5 min dans les notes du présentateur
- ⬜ Présentation orale / soutenance (5 min)
- ⬜ *(Bonus)* Démo : script ou petite application qui prend une image ou une vidéo et affiche l'alerte

---

## Structure du dépôt

```
smoke-detection-ulaval/
├── README.md
├── requirements.txt
├── affiche/                       # Affiche finale A1 en LaTeX (modèle du cours)
│   ├── affiche.tex                # Source LaTeX (format A1 portrait)
│   ├── affiche.pdf                # Affiche compilée (prête à imprimer)
│   ├── figures.py                 # Génération des figures 300 DPI à taille d'impression (→ fig/)
│   ├── fig/                       # Figures et photos intégrées à l'affiche
│   └── logo/                      # Logo Université Laval
├── src/
│   ├── audit_dfire.py             # Audit de D-Fire (classes, résolutions, doublons…)
│   ├── prepare_dfire.py           # Indexation de D-Fire + splits → data/metadata.csv
│   ├── resize_dfire.py            # Redimensionnement des images D-Fire (320 px)
│   ├── data.py                    # Dataset / DataLoader
│   ├── models.py                  # Définition des modèles
│   ├── train.py                   # Entraînement
│   ├── evaluate.py                # Métriques et évaluation
│   ├── inference_figlib.py        # Phase 7 : inférence sur séquences FIgLib
│   ├── phase9_robustness.py       # Phase 9 : robustesse caméras jamais vues (D-Fire → FIgLib)
│   └── generate_poster_figures.py # Phase 10 : figures 300 DPI (maquette préliminaire)
├── notebooks/                     # Notebooks d'analyse et d'expérimentation (Phases 2, 6, 7, 8, 9)
├── results/                       # Checkpoints (best.pt), métriques et figures (dont poster_figures/)
└── data/                          # (ignoré par git) données brutes, metadata.csv, audits
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Puis, après avoir placé D-Fire dans `data/raw/dfire_full/` :

```bash
python -m src.audit_dfire      # audit du jeu de données
python -m src.prepare_dfire    # génère data/metadata.csv
```

## Travail sur Kaggle

Le code est sur GitHub (dépôt privé), les données sont dans un **dataset Kaggle privé** (`dfire-320`, créé par `python -m src.resize_dfire`, partagé avec l'équipe). Chacun entraîne sur son propre quota de GPU.

Réglages du notebook : **Accelerator** = GPU, **Internet** = On, dataset `dfire-320` ajouté en entrée, secret `GITHUB_TOKEN` activé (token GitHub en lecture seule pour ce dépôt, fourni par le propriétaire ; ne jamais l'écrire dans le code ni dans un commit).

1. **Vérifier GPU et données** : `torch.cuda.is_available()`, lecture de `metadata.csv`.
2. **Cloner le dépôt** avec le token (secret), en supprimant d'abord l'ancien dossier pour récupérer la dernière version.
3. `%cd /kaggle/working/smoke-detection-ulaval`
4. **Entraîner** (la racine des données dépend du nom d'utilisateur Kaggle) :

```bash
# baseline
python -u -m src.train --root /kaggle/input/datasets/<utilisateur>/dfire-320 --model simple_cnn --out /kaggle/working/results

# modèle pré-entraîné (poids ImageNet : lr plus faible pour le backbone, gelé pendant 1 époque)
python -u -m src.train --root /kaggle/input/datasets/<utilisateur>/dfire-320 --model resnet50 \
       --lr 1e-3 --lr-backbone 1e-4 --freeze-epochs 1 --out /kaggle/working/results
```

Modèles disponibles : `simple_cnn`, `mobilenet_v3`, `resnet50`, `efficientnet_b0`, `efficientnet_b3`.

5. Résultats dans `/kaggle/working/results/<modèle>_seed<seed>/`. Ils **disparaissent à la fin de la session** : utiliser **Save Version → Save & Run All (Commit)** pour les conserver dans l'onglet Output, et recopier les `metrics.json` dans le dépôt (`results/`).
