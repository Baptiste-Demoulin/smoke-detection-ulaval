# Détection précoce des fumées de feux de forêt par apprentissage automatique

**Université Laval — Équipe 23**  
Fatima Maama · Sara Laouini · Baptiste Demoulin · Antonin Biernacki

> **Problématique.** Comment détecter automatiquement et rapidement les fumées de feux de forêt à partir d'images de caméras de surveillance, tout en contrôlant le taux de fausses alertes et en assurant la généralisation à des caméras jamais vues ?

**Livrables principaux :**
- **[Affiche scientifique A1 (PDF)](affiche/affiche.pdf)** — source LaTeX reproductible dans [`affiche/affiche.tex`](affiche/affiche.tex) et script des figures [`affiche/figures.py`](affiche/figures.py)
- **[Proposition initiale du projet (PDF)](docs/proposition_projet.pdf)**

---

## Sommaire

1. [Faits marquants](#faits-marquants)
2. [Contexte et démarche](#contexte-et-démarche)
3. [Jeux de données et découpage sans fuite](#jeux-de-données-et-découpage-sans-fuite)
4. [Modèles et protocole expérimental](#modèles-et-protocole-expérimental)
5. [Résultats](#résultats)
   - [5.1 Benchmark sur D-Fire (3 graines)](#51-benchmark-sur-d-fire-3-graines)
   - [5.2 Analyse des erreurs, Grad-CAM et négatifs difficiles](#52-analyse-des-erreurs-grad-cam-et-négatifs-difficiles)
   - [5.3 Détection précoce et plus petite fumée repérable (FIgLib)](#53-détection-précoce-et-plus-petite-fumée-repérable-figlib)
   - [5.4 Réduction des fausses alertes par règle de persistance](#54-réduction-des-fausses-alertes-par-règle-de-persistance)
   - [5.5 Robustesse inter-jeux, caméras inédites et limites terrain](#55-robustesse-inter-jeux-caméras-inédites-et-limites-terrain)
6. [Discussion et pistes d'amélioration](#discussion-et-pistes-damélioration)
7. [Structure du dépôt](#structure-du-dépôt)
8. [Installation et reproductibilité](#installation-et-reproductibilité)
9. [Références](#références)

---

## Faits marquants

| Axe d'évaluation | Résultat clé |
|---|---|
| **Meilleur modèle sur D-Fire** | **EfficientNet-B0** (4,0 M paramètres, 1,41 ms/img sur Apple MPS) atteint **AP = 0,978 ± 0,001** et **F1 = 0,942 ± 0,002** sur 3 graines (+9,8 pts d'AP vs CNN simple, aussi bon que ResNet50 qui est 6× plus lourd). |
| **Test hors domaine (84 caméras FIgLib)** | Sans adaptation, tous les réseaux pré-entraînés perdent **~37 points d'AP** (AP ≈ **0,60–0,61**) et le CNN simple tombe au niveau du hasard (AP = **0,498**). |
| **Décalage de domaine vs caméras inédites** | Après un fine-tuning de 4 époques sur 21 sites FIgLib, l'AP d'EfficientNet-B0 passe de **0,633 à 0,732**, **identique sur sites vus (0,732) et 9 sites jamais vus (0,732)**. La baisse initiale vient donc avant tout du *domain shift* (gros plans D-Fire vs vues grand angle lointaines FIgLib). |
| **Réduction des fausses alertes** | Sur **98,6 heures** d'images sans feu, une règle de persistance de **N images consécutives** fait chuter les fausses alertes d'EfficientNet-B0 (graine 2) de **15,5 à 2,8 FA/h (÷ 5,5)** à N = 5. Dès **N = 2**, les fausses alertes sont divisées par 2 tout en conservant **56,7 %** de détection (contre 57,3 % à N = 1). |
| **Limites terrain identifiées** | Au seuil 0,5, rappel très faible sur les caméras monochromes (`mobo-m`, **0,05**), de nuit (**0,09**, 5 séquences) et le matin (**0,17**). Les fausses alertes viennent surtout des nuages bas, de la brume et des salissures du dôme optique. |

---

## Contexte et démarche

Les réseaux de caméras installées sur des sommets forestiers produisent en continu un volume d'images qu'un opérateur humain ne peut surveiller seul. Détecter un panache dans les **premières minutes** suivant l'éclosion permet de déclencher une intervention avant la propagation du feu.

Nous modélisons la détection comme un **problème de classification binaire d'images** (« fumée » / « pas de fumée ») suivi d'un filtrage temporel sur séquences :

```text
Image caméra (224 × 224) ──► CNN ──► Probabilité p ──► Seuil (p ≥ 0,5) ──► N images consécutives ? ──► Alerte
```

Le projet a été mené de bout en bout selon un protocole reproductible :
1. **Audit et préparation sans fuite** des images D-Fire.
2. **Comparaison équitable** d'un CNN simple entraîné de zéro face à trois architectures pré-entraînées sur ImageNet, chacune évaluée sur **3 graines aléatoires**.
3. **Analyse des erreurs et explicabilité** (erreurs communes, cartes Grad-CAM, réentraînement pondéré sur négatifs difficiles).
4. **Évaluation opérationnelle sur séquences réelles FIgLib**, avec le délai de détection, la plus petite fumée repérable et une règle de persistance temporelle.
5. **Étude de robustesse hors domaine**, avec le transfert D-Fire → FIgLib sur 84 caméras, une expérience sites vus contre sites inédits et un diagnostic des conditions limites.

---

## Jeux de données et découpage sans fuite

| Jeu de données | Contenu utilisé | Rôle dans le projet | Source |
|---|---|---|---|
| **D-Fire** [1] | **21 527 images** annotées (5 867 fumée seule, 4 658 feu et fumée, 1 164 feu seul, 9 838 négatifs incluant des distracteurs visuels, soit 48,9 % avec fumée) | Entraînement, validation et test standard | [github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset) |
| **FIgLib (HPWREN)** [2] | **150 séquences** (1 image/min, ±40 min autour de l'éclosion `t = 0`), **84 caméras fixes** sur **30 sites** (**11 733 images**, dont 5 803 avant éclosion et 5 930 après) | Détection précoce, fausses alertes et test hors domaine | [hpwren.ucsd.edu/FIgLib](https://www.hpwren.ucsd.edu/FIgLib/) *(crédit HPWREN, https://www.hpwren.ucsd.edu/)* |

### Protocole anti-fuite sur D-Fire (`src/audit_dfire.py`, `src/prepare_dfire.py`)

L'audit de D-Fire a confirmé **0 image corrompue** et **0 doublon exact**, mais mis en évidence 3 366 résolutions différentes et trois sources (`WEB`, `AoF`, `PublicDataset`), dont des extraits vidéo (`AoF`) contenant des images consécutives quasi identiques. Comme D-Fire ne fournit pas d'identifiant de caméra et que les numéros d'images sont ordonnés par catégorie :
- **Test (4 306 images)**, split officiel contigu de D-Fire conservé intact.
- **Validation (2 600 images)**, environ 15 % du train tirés par **tranches contiguës de 100 images** par source, avec choix de graine équilibrant la proportion de fumée.
- **Tampon anti-fuite (470 images retirées)**, 10 images écartées de chaque côté de chaque tranche de validation afin d'empêcher des images vidéo voisines de fuiter entre train et validation.
- **Train (14 151 images)**, formé des images restantes.

| Split | Sans fumée (0) | Fumée (1) | Total | % fumée |
|---|---:|---:|---:|---:|
| Train | 7 233 | 6 918 | 14 151 | 48,9 % |
| Validation | 1 329 | 1 271 | 2 600 | 48,9 % |
| Test (officiel) | 2 225 | 2 081 | 4 306 | 48,3 % |

---

## Modèles et protocole expérimental

Toutes les images sont redimensionnées en **224 × 224** et normalisées (statistiques ImageNet). Les augmentations (`RandomResizedCrop`, retournement horizontal, `ColorJitter`, léger `GaussianBlur`) sont appliquées uniquement à l'entraînement.

| Modèle | Pré-entraînement | Paramètres | Temps d'inférence (Apple MPS) | Protocole d'entraînement |
|---|---|---:|---:|---|
| **CNN simple** (4 blocs) | Aucun (de zéro) | 0,39 M | 1,60 ms / img | 1 graine (`42`), 30 ép. max, patience 6, `lr = 1e-3` |
| **MobileNetV3-Large** [4] | ImageNet | 4,20 M | **0,95 ms / img** | 3 graines (`42, 1, 2`), 15 ép. max, patience 4 |
| **ResNet50** [5] | ImageNet | 23,51 M | 2,64 ms / img | 3 graines (`42, 1, 2`), 15 ép. max, patience 4 |
| **EfficientNet-B0** [3] | ImageNet | **4,01 M** | 1,41 ms / img | 3 graines (`42, 1, 2`), 15 ép. max, patience 4 |

*Les temps d'inférence sont des moyennes sur les graines disponibles. La première mesure de chaque architecture (graine 42) inclut un temps de chauffe du GPU (par exemple 1,54 ms puis 0,65 ms pour MobileNetV3). Ces valeurs donnent un ordre de grandeur, pas un classement fin.*

Pour les trois réseaux pré-entraînés, l'affinage s'effectue en **deux temps**. La tête de classification est d'abord entraînée seule pendant 1 époque (`freeze-epochs = 1`, `lr = 1e-3`), puis l'ensemble du réseau est affiné avec un taux d'apprentissage 10× plus faible pour le backbone (`lr-backbone = 1e-4`), optimiseur AdamW et scheduler cosinus. Le meilleur checkpoint est retenu selon l'**Average Precision (AP)** de validation.

Les 10 entraînements ont été lancés sur un GPU Tesla T4 de Kaggle (notebooks `phase3*`, `phase4*` et `phase5*`), avec le code de `src/` et la version redimensionnée de D-Fire produite par `src/resize_dfire.py`. Les sorties de ces notebooks contiennent les journaux complets et les métriques de test de chaque run.

---

## Résultats

### 5.1 Benchmark sur D-Fire (3 graines)

<p align="center">
  <img src="affiche/fig/labo.png" alt="Performances sur le test D-Fire" width="700">
</p>

**Performances sur le jeu de test officiel D-Fire (4 306 images, seuil 0,5 — moyenne ± écart-type) :**

| Modèle | Graines | Précision | Rappel | F1 | AP | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN simple | 1 | 0,821 | 0,831 | 0,826 | 0,880 | 0,900 | 352 | 376 |
| MobileNetV3 | 3 | 0,921 ± 0,031 | 0,927 ± 0,006 | 0,924 ± 0,015 | 0,970 ± 0,008 | 0,975 ± 0,009 | 152 ± 13 | 167 ± 72 |
| ResNet50 | 3 | 0,930 ± 0,026 | 0,936 ± 0,011 | 0,933 ± 0,017 | 0,976 ± 0,008 | 0,979 ± 0,006 | 134 ± 23 | 147 ± 59 |
| **EfficientNet-B0** | **3** | **0,943 ± 0,004** | **0,941 ± 0,008** | **0,942 ± 0,002** | **0,978 ± 0,001** | **0,981 ± 0,001** | **123 ± 16** | **119 ± 10** |
| *Ensemble 3 × EfficientNet-B0* | — | *0,946* | *0,947* | *0,947* | *0,981* | — | *110* | *112* |
| *Ensemble 9 runs (3 × 3)* | — | *0,950* | *0,950* | *0,950* | *0,980* | — | *104* | *104* |

**Constats principaux :**
- Le transfert d'apprentissage depuis ImageNet apporte **+9 à +10 points d'AP** et **+10 à +12 points de F1** par rapport au CNN simple.
- **EfficientNet-B0** est à la fois le plus performant et le plus stable d'une graine à l'autre (`± 0,002` en F1), pour seulement 4,0 M de paramètres. ResNet50 (23,5 M) n'offre aucun gain significatif.
- Le réglage du seuil optimal sur la validation D-Fire produit des seuils très bas et instables (`0,02` à `0,48` selon la graine), révélant des probabilités mal calibrées.

---

### 5.2 Analyse des erreurs, Grad-CAM et négatifs difficiles

L'analyse des 9 exécutions pré-entraînées (`notebooks/phase6_*.ipynb`, `results/phase6/`) identifie un noyau dur d'erreurs systématiques, avec **27 fumées manquées par les 9 runs** (FN communs) et **38 images sans fumée classées positives par les 9 runs** (FP communs). L'examen visuel d'un échantillon de ces erreurs montre, côté FN, des scènes nocturnes très sombres et des fumées peu contrastées, proches des nuages ou de la brume. Côté FP, on trouve des sources lumineuses intenses, des effets atmosphériques et des scènes avec flammes visibles. Sur les images sans fumée du test, le taux de fausses alertes d'EfficientNet-B0 (graine 42) est de 22,3 % en présence de feu annoté, contre 3,1 % sans feu.

Les cartes **Grad-CAM** comparant EfficientNet-B0, MobileNetV3 et ResNet50 sur 4 cas difficiles (`WEB11524.jpg`, `WEB11742.jpg`, `AoF08117.jpg`, `AoF08119.jpg`) montrent que les architectures activent parfois des régions du ciel, de l'horizon ou des flammes voisines ([`results/phase6/comparaison_gradcam_3_modeles.png`](results/phase6/comparaison_gradcam_3_modeles.png)).

Deux expériences de sur-échantillonnage de négatifs difficiles **du jeu d'entraînement** ont été testées sur EfficientNet-B0 (graine 42, évaluation sur le test D-Fire, 4 306 images, seuil 0,5) :
- **×2**, poids 2 pour les 913 images d'entraînement avec feu mais sans fumée
- **×3**, poids 3 pour les 38 faux positifs du modèle initial sur l'entraînement, sans feu ni fumée annotés (ces 38 images ne sont pas les 38 FP communs du test cités plus haut).

| Modèle (EfficientNet-B0) | TN | FP | FN | TP | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial (graine 42) | 2 113 | **112** | 140 | 1 941 | **0,9454** | 0,9327 | 0,9390 |
| Négatifs difficiles ×2 (913 images avec feu) | 2 111 | 114 | 123 | 1 958 | 0,9450 | 0,9409 | **0,9429** |
| Négatifs difficiles ×3 (38 faux positifs du train) | 2 096 | 129 | **121** | **1 960** | 0,9382 | **0,9419** | 0,9400 |

La pondération réduit les faux négatifs (-17 à -19 FN), mais ne diminue pas les faux positifs au seuil fixe 0,5 (+2 et +17 FP). Chaque variante n'a été entraînée qu'avec une graine, et ces écarts sont du même ordre que la variabilité entre graines (écart-type de 16 FN pour EfficientNet-B0), ils ne sont donc pas concluants. La réduction des fausses alertes passe plutôt par un traitement temporel (section 5.4).

---

### 5.3 Détection précoce et plus petite fumée repérable (FIgLib)

Sur **150 séquences FIgLib** (`src/inference_figlib.py`, `notebooks/phase7_figlib.ipynb`, `results/phase7/`), chaque image est évaluée chronologiquement de -40 min à +40 min autour de l'éclosion :

| Modèle (seuil 0,5, 150 séquences) | Séquences détectées | Taux de détection | Délai moyen (s) | Délai médian (s) | Séquences avec FA avant éclosion |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 (graine 42) | 84 / 150 | 56,0 % | 506 s | 0 s | 63 (42,0 %) |
| EfficientNet-B0 (graine 1) | 105 / 150 | 70,0 % | 387 s | 0 s | 81 (54,0 %) |
| EfficientNet-B0 (graine 2) | 86 / 150 | 57,3 % | 516 s | 239 s | **53 (35,3 %)** |
| ResNet50 (graine 42) | 112 / 150 | 74,7 % | 364 s | 0 s | 90 (60,0 %) |
| MobileNetV3 (graine 42) | 113 / 150 | 75,3 % | 316 s | 0 s | 90 (60,0 %) |

*Un délai médian de `0 s` s'explique en partie par des modèles déjà au-dessus du seuil avant l'éclosion (taux élevé de fausses alertes pré-éclosion). Augmenter le seuil seul (tests à `0,6`, `0,7`, `0,8` dans `results/phase7_thr*/`) réduit les fausses alertes pré-éclosion (jusqu'à 16,7 % pour EfficientNet-B0 s42 à 0,8), mais abaisse le taux de détection à 40,0 % et allonge le délai moyen à 779 s.*

**Plus petite fumée repérable** (`notebooks/phase7_smallest_smoke.ipynb`, `results/phase7_smoke_size/`)  
Sur **309 images FIgLib** disposant de boîtes englobantes annotées (seuil 0,5), les plus petits panaches détectés occupent **0,020 % à 0,028 %** de la surface totale de l'image (surface médiane des fumées détectées de **0,40 % à 0,43 %**).

---

### 5.4 Réduction des fausses alertes par règle de persistance

Pour limiter les alertes intempestives sans recourir à un seuil trop strict, une alerte n'est déclenchée qu'après **N images positives consécutives** (`notebooks/phase8_false_alarms.ipynb`, `results/phase8/`). L'évaluation porte sur **98,6 heures** d'images sans feu (périodes pré-éclosion des 150 séquences FIgLib, seuil 0,5) :

<p align="center">
  <img src="affiche/fig/persistance.png" alt="Réduction des fausses alertes par règle de persistance" width="700">
</p>

| Modèle | N = 1 (FA/h) | N = 2 (FA/h) | N = 3 (FA/h) | N = 5 (FA/h) | Réduction (N = 1 → 5) | Détection N = 1 → N = 2 |
|---|---:|---:|---:|---:|---:|---:|
| **EfficientNet-B0 (graine 2)** | **15,5** | **7,4** | **4,8** | **2,8** | **÷ 5,5** | **57,3 % → 56,7 %** |
| EfficientNet-B0 (graine 42) | 17,7 | 8,4 | 5,4 | 3,0 | ÷ 5,8 | 56,0 % → 49,3 % |
| EfficientNet-B0 (graine 1) | 25,0 | 12,0 | 7,7 | 4,4 | ÷ 5,7 | 70,0 % → 66,7 % |
| MobileNetV3 (graine 42) | 25,9 | 12,4 | 7,9 | 4,6 | ÷ 5,6 | 75,3 % → 69,3 % |
| ResNet50 (graine 42) | 28,4 | 13,7 | 8,7 | 5,1 | ÷ 5,6 | 74,7 % → 68,7 % |

**N = 2** divise les fausses alertes par heure par 2 pour un impact minimal sur le taux de détection d'EfficientNet-B0 (graine 2), tandis que **N = 5** les divise par 5,5 au prix d'un délai supplémentaire de quelques minutes.

*Cette mesure a ses limites. Le compteur repart à zéro après chaque alerte, si bien qu'une longue suite d'images positives produit environ une alerte toutes les N images, et une partie de la réduction est donc mécanique. Mesurée par séquence, la part de séquences avec au moins une fausse alerte avant éclosion baisse moins (EfficientNet-B0 graine 2, 35,3 % à N = 1, 33,3 % à N = 2, 30,0 % à N = 5). Enfin, la graine 2 et N = 2 ont été retenus comme meilleure configuration sur ces mêmes 150 séquences.*

---

### 5.5 Robustesse inter-jeux, caméras inédites et limites terrain

Les 10 modèles entraînés sur D-Fire ont été évalués sans aucune adaptation sur les **11 733 images FIgLib** couvrant **84 caméras jamais vues** (`src/phase9_robustness.py`, `results/phase9/`).

<p align="center">
  <img src="affiche/fig/chute.png" alt="Dégradation D-Fire vers FIgLib" width="48%">
  <img src="affiche/fig/sites.png" alt="Expérience sites vus contre sites jamais vus" width="48%">
</p>

**1. Dégradation inter-jeux (D-Fire → FIgLib, seuil 0,5) :**

| Architecture | AP D-Fire | AP FIgLib | Δ AP | F1 D-Fire | F1 FIgLib | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|
| CNN simple (1 graine) | 0,880 | 0,498 | −0,382 | 0,826 | 0,566 | −0,260 |
| MobileNetV3 (3 graines) | 0,970 ± 0,008 | 0,597 ± 0,025 | −0,374 | 0,924 ± 0,015 | 0,501 ± 0,082 | −0,423 |
| ResNet50 (3 graines) | 0,976 ± 0,008 | **0,610 ± 0,016** | **−0,365** | 0,933 ± 0,017 | 0,487 ± 0,048 | −0,446 |
| EfficientNet-B0 (3 graines) | 0,978 ± 0,001 | 0,607 ± 0,011 | −0,372 | 0,942 ± 0,002 | 0,464 ± 0,043 | −0,478 |

**2. Séparation *domain shift* vs caméras jamais vues**  
Pour déterminer si cette perte de ~37 points d'AP provient de la nouveauté des caméras ou du changement de domaine visuel, `efficientnet_b0_seed42` a été affiné pendant 4 époques sur **21 sites FIgLib** (6 675 images, checkpoint retenu à l'époque 1, meilleure AP sur la validation des sites vus) puis évalué sur des séquences inédites des sites vus et sur **9 sites totalement absents de l'entraînement** (`mg`, `ml`, `mpo`, `rm`, `sdsc`, `stgo`, `syp`, `wc`, `wilson` — 3 328 images) :

| Régime d'évaluation (EfficientNet-B0 graine 42, seuil 0,5) | AP | ROC-AUC | F1 | Précision | Rappel |
|---|---:|---:|---:|---:|---:|
| D-Fire (test standard, référence) | 0,978 | 0,981 | 0,939 | 0,945 | 0,933 |
| Sans adaptation → **9 sites jamais vus** | 0,633 | 0,584 | 0,487 | 0,569 | 0,426 |
| Affiné FIgLib (21 sites) → séquences inédites sur **sites vus** | **0,732** | 0,669 | 0,596 | 0,674 | 0,535 |
| Affiné FIgLib (21 sites) → **9 sites jamais vus** | **0,732** | **0,698** | **0,652** | 0,619 | 0,688 |

Un court fine-tuning fait gagner **+9,8 points d'AP** et **+16,4 points de F1** sur les 9 sites inédits, avec une **AP identique entre sites vus et sites jamais vus (0,732, soit 0,7319 contre 0,7316)**. Les séquences des sites vus servent aussi à choisir le checkpoint, ce qui avantage légèrement leur score. L'AP des sites inédits, elle, n'est pas biaisée, ce qui renforce la conclusion. Le facteur limitant est donc bien le **décalage de domaine** (gros plans D-Fire contre panoramas montagneux grand angle FIgLib), et non un surapprentissage au décor d'une caméra donnée.

**3. Limites terrain identifiées (EfficientNet-B0 graine 42, seuil 0,5) :**

| Condition (FIgLib) | Séquences | Rappel | Observations |
|---|---:|---:|---|
| Journée (11 h–17 h) | 121 | 0,43 | Meilleure plage opérationnelle (AP = 0,639) |
| Matin avec brume (5 h–11 h) | 39 | **0,17** | Tranche horaire du matin, brume et soleil rasant non mesurés directement (AP = 0,398) |
| Nuit (21 h–5 h) | 5 | **0,09** | Aucune fausse alerte, AP = 0,846 sur peu d'images, scores restant sous le seuil |
| Caméras couleur (`mobo-c`) | 134 | 0,38 | — |
| Caméras noir et blanc (`mobo-m`) | 10 | **0,05** | Modèles entraînés sur images couleur, AP = 0,645, scores restant sous le seuil |

Les groupes nuit et noir et blanc sont petits (valeurs indicatives). Leur AP reste correcte alors que le rappel s'effondre au seuil 0,5. Le problème tient donc surtout à des probabilités mal calibrées, d'où l'intérêt de calibrer le seuil sur le domaine cible. La tranche 17 h–21 h (17 séquences) a aussi un rappel faible (0,15). Enfin, toutes les images FIgLib postérieures à l'éclosion sont étiquetées « fumée », même lorsque le panache n'est pas encore visible, ce qui pénalise l'AP et le rappel mesurés.

Les exemples d'erreurs visuelles sont disponibles dans [`results/phase9/error_examples_figlib.png`](results/phase9/error_examples_figlib.png) et [`results/phase9/limits_analysis.png`](results/phase9/limits_analysis.png).

---

## Discussion et pistes d'amélioration

- **Adapter les données au domaine cible** en incluant dès l'entraînement des images de caméras de surveillance grand angle, en niveaux de gris, de nuit et par brume matinale.
- **Calibrer les probabilités et le seuil sur le domaine cible** (*temperature scaling* ou validation sur séquences de surveillance) afin de fiabiliser le transfert du seuil.
- **Exploiter la fixité des caméras** par soustraction de fond, différences temporelles entre images successives ou architectures spatio-temporelles (type SmokeyNet [2]) pour distinguer un panache qui s'élève d'un nuage stationnaire ou d'une salissure du dôme.

---

## Structure du dépôt

```text
smoke-detection-ulaval/
├── README.md                          # Présentation complète du projet et des résultats
├── requirements.txt                   # Dépendances Python
├── affiche/                           # Affiche finale A1 en LaTeX (prête à imprimer)
│   ├── affiche.tex                    # Source LaTeX (format A1 portrait)
│   ├── affiche.pdf                    # Affiche compilée
│   ├── figures.py                     # Script générant les figures 300 DPI (→ fig/)
│   ├── fig/                           # Figures et photos intégrées à l'affiche
│   └── logo/                          # Logo Université Laval
├── docs/
│   └── proposition_projet.pdf         # Proposition initiale du projet
├── src/                               # Code Python modulaire et reproductible
│   ├── audit_dfire.py                 # Audit de D-Fire (classes, résolutions, doublons)
│   ├── prepare_dfire.py               # Splits anti-fuite D-Fire → data/metadata.csv
│   ├── resize_dfire.py                # Redimensionnement des images (320 px)
│   ├── data.py                        # Dataset, augmentations et DataLoaders PyTorch
│   ├── models.py                      # CNN simple, MobileNetV3, ResNet50, EfficientNet-B0/B3
│   ├── train.py                       # Boucle d'entraînement et sélection du meilleur modèle
│   ├── evaluate.py                    # Métriques (AP, F1, AUC), matrices et courbes PR
│   ├── inference_figlib.py            # Inférence séquentielle et délai de détection (FIgLib)
│   └── phase9_robustness.py           # Benchmark inter-jeux, split par sites et limites terrain
├── notebooks/                         # Notebooks d'analyse et d'expérimentation
│   ├── phase2_verification_pipeline.ipynb
│   ├── phase3-4_resnet50_efficientnet_cnn_simple_seed42.ipynb  # Kaggle, graine 42 (CNN simple 30 époques)
│   ├── phase3_baseline_cnn_simple_15_epoques.ipynb             # Kaggle, premier essai du CNN simple (remplacé)
│   ├── phase4_mobilenet_v3_seed42.ipynb                        # Kaggle, graine 42
│   ├── phase5_graines_1_2.ipynb                                # Kaggle, graines 1 et 2 (6 runs)
│   ├── phase6_analyse_erreurs.ipynb
│   ├── phase6_experience_correction.ipynb
│   ├── phase6_experience_correction_2.ipynb
│   ├── phase7_figlib.ipynb
│   ├── phase7_smallest_smoke.ipynb
│   ├── phase8_false_alarms.ipynb
│   └── phase9_robustness.ipynb
└── results/                           # Checkpoints (best.pt), métriques et figures
    ├── simple_cnn_seed42/             # Baseline (30 époques max., arrêt à 29)
    ├── mobilenet_v3_seed{1,2,42}/     # 3 graines MobileNetV3
    ├── resnet50_seed{1,2,42}/         # 3 graines ResNet50
    ├── efficientnet_b0_seed{1,2,42}/  # 3 graines EfficientNet-B0
    ├── phase6/                        # Erreurs, Grad-CAM et expériences Hard Negatives
    ├── phase7/                        # Délais de détection FIgLib (seuil 0,5) + 3 exemples
    ├── phase7_thr{6,7,8}/             # Sensibilité au seuil (0,6 / 0,7 / 0,8)
    ├── phase7_smoke_size/             # Plus petite fumée repérable (309 images annotées)
    ├── phase8/                        # Règle de persistance et FA/heure (98,6 h sans feu)
    └── phase9/                        # Transfert D-Fire → FIgLib, sites inédits et limites
```

*(Le dossier `data/` contenant les images brutes D-Fire et FIgLib est exclu du dépôt via `.gitignore`.)*

---

## Installation et reproductibilité

### 1. Environnement Python

```bash
git clone https://github.com/Baptiste-Demoulin/smoke-detection-ulaval.git
cd smoke-detection-ulaval

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Préparation des données D-Fire

Télécharger [D-Fire](https://github.com/gaiasd/DFireDataset) de sorte que ses dossiers `train/` et `test/` se trouvent dans `data/raw/dfire_full/dataset/D-Fire/`, puis lancer :

```bash
python -m src.audit_dfire      # Audit des images et classes
python -m src.prepare_dfire    # Génère data/metadata.csv (splits anti-fuite)
python -m src.resize_dfire     # Génère data/processed/dfire_320/ (petit côté 320 px)
```

### 3. Entraînement d'un modèle

```bash
# Baseline CNN simple
python -m src.train --root data/processed/dfire_320 --model simple_cnn --epochs 30 --patience 6

# Modèle pré-entraîné (ex. EfficientNet-B0, protocole utilisé sur 3 graines)
python -m src.train --root data/processed/dfire_320 --model efficientnet_b0 \
    --lr 1e-3 --lr-backbone 1e-4 --freeze-epochs 1 --epochs 15 --patience 4 --seed 42
```

Modèles disponibles : `simple_cnn`, `mobilenet_v3`, `resnet50`, `efficientnet_b0`, `efficientnet_b3`.

### 4. Évaluation sur FIgLib (Phases 7 à 9)

Les checkpoints entraînés (`results/*/best.pt`) sont inclus dans le dépôt, ce qui permet de relancer directement l'évaluation hors domaine sans réentraînement :

```bash
# Phase 9 : téléchargement des 150 séquences FIgLib + évaluation des 10 runs + split par sites
python -m src.phase9_robustness --download --run-site-split
```

### 5. Régénération des figures et compilation de l'affiche A1

```bash
python affiche/figures.py
cd affiche && latexmk -pdf affiche.tex
```

---

## Références

1. P. V. A. de Venâncio, A. C. Lisboa et A. V. Barbosa (2022). *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices (D-Fire)*. Neural Computing and Applications, 34, 15349–15368.
2. A. Dewangan, Y. Pande, H.-W. Braun, F. Vernon, I. Perez, I. Altintas, G. W. Cottrell et M. H. Nguyen (2022). *FIgLib & SmokeyNet: Dataset and Deep Learning Model for Real-Time Wildland Fire Smoke Detection*. Remote Sensing, 14(4), 1007. Images fournies par [HPWREN (UC San Diego)](https://www.hpwren.ucsd.edu/).
3. M. Tan et Q. V. Le (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
4. A. Howard *et al.* (2019). *Searching for MobileNetV3*. ICCV.
5. K. He, X. Zhang, S. Ren et J. Sun (2016). *Deep Residual Learning for Image Recognition*. CVPR.
