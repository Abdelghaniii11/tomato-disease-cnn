# Classification des maladies de la feuille de tomate par apprentissage profond

> CNN de base, transfer learning (ResNet18), ablation sur l'augmentation de données, explicabilité (Grad-CAM) et **évaluation critique hors distribution sur des photos réelles**.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-red)

**Résultat principal.** Un ResNet18 pré-entraîné atteint un **F1 macro de 0,99** sur le jeu de test PlantVillage, contre 0,94 pour un CNN de base. **Ce score ne se transfère pas aux conditions réelles** : sur 10 photos externes, seules 2 sont correctement classées (voir [Limites](#6-limites-et-évaluation-en-conditions-réelles)).

---

## Sommaire

1. [Contexte et objectifs](#1-contexte-et-objectifs)
2. [Données](#2-données)
3. [Méthodologie](#3-méthodologie)
4. [Résultats](#4-résultats)
5. [Explicabilité : Grad-CAM](#5-explicabilité--grad-cam)
6. [Limites et évaluation en conditions réelles](#6-limites-et-évaluation-en-conditions-réelles)
7. [Pistes d'amélioration](#7-pistes-damélioration)
8. [Reproduire le projet](#8-reproduire-le-projet)
9. [Structure du dépôt](#9-structure-du-dépôt)
10. [Références](#10-références)
11. [Auteur](#11-auteur)

---

## 1. Contexte et objectifs

Le diagnostic précoce des maladies foliaires est un enjeu de la protection des cultures. Ce projet étudie la classification automatique de **10 états de la feuille de tomate** à partir d'images RGB.

Il prolonge un projet précédent d'agent décisionnel par apprentissage par renforcement pour la protection des cultures de tomates (simulation, données météo de la région de Kénitra).

Questions étudiées :

1. Quel gain apporte le transfer learning par rapport à un CNN entraîné de zéro ?
2. L'augmentation de données a-t-elle un effet mesurable sur ce jeu de données ?
3. Où le modèle « regarde »-t-il pour décider (Grad-CAM) ?
4. **Les performances en laboratoire se transfèrent-elles à des photos réelles ?**

## 2. Données

- **Source** : [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (version `color`), sous-ensemble **tomate**.
- **Volume** : 18 160 images, **10 classes** : Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites, Target Spot, Yellow Leaf Curl Virus, Mosaic virus, Healthy.
- **Déséquilibre** : de 56 images de test pour *Mosaic virus* à 804 pour *Yellow Leaf Curl Virus*, d'où le choix du **F1 macro** comme métrique principale.
- **Découpage** stratifié (graine 42), fait **avant** tout entraînement : 70 % train (12 712), 15 % validation (2 724), 15 % test (2 724). Le jeu de test n'est utilisé que pour l'évaluation finale ; la validation sert à sélectionner le meilleur modèle.

> Les images PlantVillage sont photographiées en laboratoire, feuille isolée sur fond uniforme (voir [Limites](#6-limites-et-évaluation-en-conditions-réelles)). Le découpage est aléatoire au niveau des images : si plusieurs photos proviennent de la même feuille, des quasi-doublons peuvent se trouver à la fois dans le train et le test, ce qui peut gonfler les scores. Ce point n'a pas été vérifié.

## 3. Méthodologie

| Élément | CNN de base | ResNet18 |
|---|---|---|
| Architecture | 3 blocs Conv-BatchNorm-ReLU-MaxPool (32, 64, 128 filtres), pooling global, Dropout 0,3, couche linéaire | ResNet18 pré-entraîné sur ImageNet, dernière couche remplacée, **fine-tuning complet** |
| Paramètres | ≈ 95 000 | ≈ 11,2 millions |
| Résolution | 128 × 128 | 224 × 224 |
| Optimiseur | Adam, lr = 1e-3 | Adam, lr = 1e-4 |
| Époques | 10 | 8 |
| Normalisation | moyenne/écart-type 0,5 | statistiques ImageNet |
| Augmentation | aucune | avec : flips horizontal/vertical, rotation ±20°, variation de luminosité/contraste ; sans : aucune |

Dans les deux cas : batch de 64, perte d'entropie croisée, sélection du meilleur point de contrôle sur l'accuracy de validation.

**Ablation.** Le passage du CNN de base à ResNet18 change trois choses à la fois (modèle, résolution, augmentation). Pour isoler l'effet de l'augmentation, un second ResNet18 a été entraîné **sans** augmentation, à résolution identique (224).

## 4. Résultats

### Comparaison sur le jeu de test PlantVillage

| Modèle | Résolution | Augmentation | F1 macro (test) |
|---|---|---|---|
| CNN de base | 128 | non | 0,939 |
| ResNet18 pré-entraîné | 224 | oui | 0,991 |
| ResNet18 pré-entraîné | 224 | non | 0,993 |

- Le **transfer learning améliore nettement la baseline** (0,939 → 0,99).
- **L'augmentation n'a pas d'effet mesurable** ici : l'écart de 0,002 est dans la variabilité attendue d'un seul entraînement. Aucune conclusion ne peut être tirée dans un sens ou dans l'autre.
- Le gain est donc attribuable au couple *poids pré-entraînés + résolution 224*. Ces deux facteurs n'ont pas été séparés.

### Détail par classe : les classes faibles de la baseline

| Classe | F1 CNN de base | F1 ResNet18 (avec augmentation) |
|---|---|---|
| Early blight | 0,84 | 0,97 |
| Target Spot | 0,89 | 0,98 |
| Spider mites | 0,92 | 0,99 |

Pour ResNet18, toutes les classes ont un F1 ≥ 0,97.

### Analyse des erreurs du CNN de base

![Matrice de confusion du CNN de base](results/confusion_baseline.png)

Les confusions les plus fréquentes concernent des maladies aux symptômes foliaires proches : *Late blight → Early blight* (13), *Target Spot → Spider mites* (13), *Leaf Mold → Septoria* (10), *Spider mites → Target Spot* (9). Les comptes de 2 ou 3 images ne sont pas significatifs.

### Stabilité de l'entraînement

La validation est instable d'une époque à l'autre pour le CNN de base (de 0,919 à 0,880 entre les époques 7 et 9), dont le meilleur point est à la dernière époque : **il n'est probablement pas totalement convergé**. Les résultats proviennent d'**un seul entraînement par configuration**, sans graine fixée pour l'entraînement ; ils peuvent varier légèrement. Une moyenne ± écart-type sur plusieurs graines serait la suite rigoureuse.

## 5. Explicabilité : Grad-CAM

Cartes obtenues avec [Grad-CAM](https://arxiv.org/abs/1610.02391) sur la dernière couche convolutive de ResNet18 (carte 7 × 7 agrandie à 224 × 224).

![Grad-CAM, exemples bien classés](results/gradcam_exemples.png)

![Grad-CAM, erreurs](results/gradcam_erreurs.png)

**Observations (qualitatives, 8 exemples par figure) :**

- La chaleur est concentrée sur la **feuille** plutôt que sur l'arrière-plan, ce qui écarte en partie l'hypothèse d'un raccourci par le fond uniforme. Elle ne l'élimine pas : un fond constant peut servir d'indice sans apparaître « chaud ».
- Les cartes sont **diffuses et centrées**, et ne suivent pas systématiquement les lésions. Sur une feuille saine, la zone chaude est aussi marquée que sur les feuilles malades.
- Parmi les erreurs, plusieurs cas montrent le modèle regardant des zones lésées mais choisissant une maladie voisine (*Target Spot* ↔ *Early blight*, *Early* ↔ *Late blight*). D'autres concernent des feuilles aux symptômes très discrets ou des images atypiques (gros plan, feuille déformée).

Grad-CAM est un indice visuel, pas une preuve que le modèle « comprend » la maladie. Sa résolution (7 × 7) limite la précision de l'interprétation. Les cartes ont été générées avec le modèle ResNet18 entraîné avec augmentation.

## 6. Limites et évaluation en conditions réelles

### Test sur 10 photos externes

Pour mesurer la généralisation, le modèle a été testé sur **10 photos hors PlantVillage** (une par classe, fonds de végétation, éclairage naturel). Modèle utilisé : **ResNet18 sans augmentation** (`best_resnet18_noaug.pt`).

![Test sur photos réelles](results/field_test.png)

| Photo | Classe annoncée par la source | Prédiction (top 1) | Confiance | Correct |
|---|---|---|---|---|
| bacterial_spot_leaf | Bacterial spot | Early blight | 0,89 | Non |
| early_blight1 | Early blight | Septoria leaf spot | 0,50 | Non |
| healthy_tomato_leaf_plant | Healthy | Early blight | 0,86 | Non |
| late_blight1 | Late blight | Late blight | 1,00 | Oui |
| leaf_mold | Leaf Mold | Late blight | 0,99 | Non |
| tomato_mosaic_virus_leaf | Mosaic virus | Yellow Leaf Curl Virus | 0,47 | Non |
| tomato_septoria_leaf_spot | Septoria leaf spot | Early blight | 1,00 | Non |
| tomato_spider_mites_leaf_damage | Spider mites | Early blight | 0,96 | Non |
| tomato_target_spot_Corynespora | Target Spot | Septoria leaf spot | 0,99 | Non |
| tomato_yellow_leaf_curl_virus | Yellow Leaf Curl Virus | Yellow Leaf Curl Virus | 0,45 | Oui (ex æquo avec Septoria : 0,45) |

Les photos proviennent de pages web publiques. Elles restent la propriété de leurs auteurs et ne sont pas redistribuées individuellement dans ce dépôt : la figure ci-dessus n'est fournie qu'à titre d'illustration des résultats. La classe annoncée est celle indiquée par la page d'origine.

### Ce que ce test montre

- **Le score de 0,99 ne reflète pas des conditions réelles.** Seules 2 images sur 10 sont correctement classées, dont une à égalité de probabilité avec une autre classe. Pour 7 des 8 erreurs, la bonne classe n'apparaît pas dans le top 3.
- **La confiance du modèle est trompeuse.** Plusieurs erreurs ont une probabilité softmax supérieure à 0,95 (Septoria prédit « Early blight » à 1,00, Leaf Mold prédit « Late blight » à 0,99). Ces valeurs ne doivent pas être interprétées comme une fiabilité.
- **Une feuille saine est classée malade** (Early blight, 0,86). Un faux positif de ce type serait un échec grave pour un usage réel.
- *Early blight* est prédite 5 fois sur 10. Hypothèse (non vérifiée) : le modèle associe des teintes ou textures jaune-brun de PlantVillage à cette classe.

### Limites de ce test

- **10 images seulement**, une par classe : c'est une observation qualitative, **aucun pourcentage de performance ne doit en être déduit**.
- **Étiquettes issues des sources web**, **non vérifiées par un expert** en phytopathologie.
- Un seul modèle testé (sans augmentation). Le modèle avec augmentation pourrait se comporter différemment, ce qui n'a pas été vérifié.
- Les causes de l'échec (fond de végétation, éclairage, cadrage, plante entière, résolution) **n'ont pas été séparées** expérimentalement.

### Autres limites

- Jeu de données de laboratoire à fond uniforme et risque de quasi-doublons train/test (voir §2).
- Un seul entraînement par configuration, sans intervalle de confiance.
- Le modèle ne fournit pas de calibration de la confiance ni de rejet des images hors distribution.
- **Ce modèle n'est pas destiné à un usage de diagnostic réel.**

## 7. Pistes d'amélioration

1. **Données de terrain** : fine-tuning ou entraînement sur un jeu d'images prises en conditions réelles (par exemple PlantDoc, dont le contenu et la licence restent à vérifier pour la tomate).
2. **Robustesse** : augmentation plus forte (fonds variés, recadrages aléatoires, changements d'éclairage), puis nouvelle comparaison sur photos réelles.
3. **Détection ou segmentation de la feuille** avant classification, pour réduire l'influence du fond.
4. **Calibration** (température scaling) et détection d'images hors distribution.
5. **Rigueur statistique** : plusieurs graines, moyenne ± écart-type, et jeu de test de terrain plus grand, étiqueté par un expert.
6. **Découpage sans fuite** : regrouper les images par feuille ou plante d'origine, si l'information est disponible.
7. **Déploiement embarqué** : export ONNX et test sur un dispositif léger (lien avec la robotique agricole).

## 8. Reproduire le projet

**Environnement** : Python 3.9+. Un GPU est nécessaire en pratique pour l'entraînement (Google Colab ou Kaggle, GPU T4) ; l'inférence sur quelques images fonctionne sur CPU.

```bash
git clone https://github.com/Abdelghaniii11/tomato-disease-cnn.git
cd tomato-disease-cnn
pip install -r requirements.txt
```

**Données** : télécharger [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) depuis Kaggle et le décompresser dans un dossier `data/` (le script y cherche automatiquement le dossier `color`). Ne jamais versionner de jeton d'API.

**Entraînement et évaluation** (CNN de base, ResNet18 avec et sans augmentation, Grad-CAM) :

```bash
python scripts/train.py --data-dir data
```

Les poids sont enregistrés à la racine (`best_cnn.pt`, `best_resnet18.pt`, `best_resnet18_noaug.pt`) et les figures dans `results/`. Sous Windows, ajouter `--workers 0` en cas d'erreur liée au chargement des données.

**Inférence sur vos propres photos** :

```bash
# placer best_resnet18_noaug.pt à la racine et vos images dans un dossier field/
python scripts/test_field.py
```

**Poids du modèle** : [best_resnet18_noaug.pt](https://github.com/Abdelghaniii11/tomato-disease-cnn/releases/download/v1.0/best_resnet18_noaug.pt)

## 9. Structure du dépôt

```
tomato-disease-cnn/
├── README.md
├── requirements.txt
├── scripts/
│   ├── train.py
│   └── test_field.py
└── results/
    ├── confusion_baseline.png
    ├── gradcam_exemples.png
    ├── gradcam_erreurs.png
    └── field_test.png
```

## 10. Références

- Hughes, D. P. et Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.

## 11. Auteur

**Abdelghani EL KHCHIN**
Contact : abdelghani4elkhchin@gmail.com · GitHub : [Abdelghaniii11](https://github.com/Abdelghaniii11)
