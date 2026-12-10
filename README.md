# Reconnaissance des billets FCFA

Projet de Deep Learning visant à reconnaître automatiquement cinq coupures de billets en francs CFA (XOF) à partir d'une photographie.

## 1. Présentation du projet

L'objectif est de développer un système de classification d'images capable d'identifier les cinq dénominations suivantes :

- 500 FCFA
- 1 000 FCFA
- 2 000 FCFA
- 5 000 FCFA
- 10 000 FCFA

Le système repose sur un réseau de neurones convolutif pré-entraîné et adapté à cette tâche grâce au transfert d'apprentissage (*Transfer Learning*).

Deux versions successives du dataset ont été constituées afin de réaliser des expérimentations et de comparer les performances du modèle.

## 2. Architecture technologique

| Technologie | Rôle |
|---|---|
| Python | Langage de programmation |
| TensorFlow / Keras | Framework de Deep Learning |
| MobileNetV3Small | Architecture CNN pré-entraînée sur ImageNet |
| NumPy | Manipulation des tableaux et des prédictions |
| Matplotlib / Seaborn | Visualisation des résultats |
| Scikit-learn | Évaluation et métriques de classification |
| Pillow | Chargement et vérification des images |
| Git / GitHub | Versionnement du projet |

### Choix du modèle

Le modèle retenu est MobileNetV3Small, une architecture convolutive légère adaptée aux applications nécessitant un coût de calcul relativement réduit.

L'apprentissage repose sur deux phases :

1. **Feature Extraction :** les couches pré-entraînées de MobileNetV3Small sont gelées. Seule la tête de classification est entraînée.
2. **Fine-tuning :** certaines couches profondes du réseau sont dégelées afin d'adapter les caractéristiques extraites à la reconnaissance des billets FCFA.

La tête de classification comprend :

- `GlobalAveragePooling2D` ;
- `Dropout` avec un taux de 0,3 ;
- `Dense` de 5 neurones avec activation Softmax.

La fonction de perte utilisée est `sparse_categorical_crossentropy`, avec l'optimiseur Adam.

## 3. Organisation du projet

```text
reconnaissance-fcfa/
│
├── dataset/
│   ├── version_1/
│   │   ├── raw/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── version_2/
│       ├── raw/
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   ├── best_model.keras
│   ├── feature_extraction_best.keras
│   ├── finetuning_best.keras
│   └── version_2/
│       ├── feature_extraction_best.keras
│       └── finetuning_best.keras
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── check_dataset.py
│   ├── prepare_dataset.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── finetune.py
│   ├── evaluate.py
│   ├── plot_history.py
│   └── predict.py
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── training_curves.png
│   ├── training_history.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── test_predictions.csv
│   ├── error_analysis/
│   └── version_2/
│       ├── training_history.csv
│       ├── classification_report.txt
│       ├── confusion_matrix.csv
│       └── confusion_matrix.png
│
├── template/
│   ├── architecture_modele.png
│   ├── matice_confusion.png
│   ├── Courbe_apprentissage01.png
│   ├── analyse_resultat_train.png
│   ├── analyse_resultat_train01.png
│   └── image_evaluation_|_nouvelle_image/
│
├── predire.py
├── app.py
├── verification.py
├── requirements.txt
├── mise_en_place.md
└── README.md
```

**Remarque :** les modèles et résultats directement placés dans `models/` et `results/` correspondent aux premiers travaux de la version 1. Les modèles et résultats de la version 2 sont conservés dans leurs sous-répertoires respectifs.

Les scripts principaux de traitement, d'entraînement et d'évaluation sont regroupés dans `src/`.

## 4. Constitution des datasets

Chaque version contient 150 images réparties équitablement entre les cinq classes.

| Dénomination | Nombre d'images |
|---|---:|
| 500 FCFA | 30 |
| 1 000 FCFA | 30 |
| 2 000 FCFA | 30 |
| 5 000 FCFA | 30 |
| 10 000 FCFA | 30 |
| **Total** | **150** |

### Répartition des données

Pour chaque dénomination, les images sont réparties de la manière suivante :

| Ensemble | Images par classe | Total |
|---|---:|---:|
| Entraînement | 16 | 80 |
| Validation | 4 | 20 |
| Test | 10 | 50 |
| **Total** | **30** | **150** |

### Version 1

La première version est constituée de photographies personnelles de cinq billets physiques, avec 30 photographies par dénomination.

### Version 2

La deuxième version s'appuie sur des images issues du dataset **XOF Money Recognition**, publié par Beetho sur Roboflow Universe, complétées par des photographies personnelles, notamment pour disposer du nombre requis d'images de 10 000 FCFA.

La licence annoncée pour le dataset source est CC BY 4.0.

Les images retenues ont été organisées manuellement afin de constituer cinq classes de 30 images chacune.

Source du dataset : [XOF Money Recognition – Roboflow Universe](https://universe.roboflow.com/)

*La page exacte du dataset utilisé doit être renseignée dans cette documentation avant diffusion.*

## 5. Préparation et chargement des images

La préparation des données est effectuée à l'aide du script `src/prepare_dataset.py`.

Ce script :

- vérifie que les images peuvent être ouvertes ;
- contrôle le nombre d'images disponibles dans chaque classe ;
- mélange les images avec une graine aléatoire fixe ;
- répartit les images entre les ensembles d'entraînement, de validation et de test ;
- copie les images dans les répertoires correspondants.

Le chargement des données est ensuite effectué dans `src/data_loader.py` à l'aide de la fonction Keras `image_dataset_from_directory`.

Paramètres utilisés :

| Paramètre | Valeur |
|---|---|
| Taille des images | 224 × 224 pixels |
| Canaux | RGB |
| Taille du batch | 8 |
| Nombre de classes | 5 |
| Type des labels | Entiers |
| Préchargement | `tf.data.AUTOTUNE` |

L'ordre des classes est fixé explicitement :

```python
CLASS_NAMES = [
    "500",
    "1000",
    "2000",
    "5000",
    "10000"
]
```

Cet ordre est conservé pour interpréter correctement les sorties du modèle.

## 6. Entraînement du modèle

Le modèle est construit dans `src/model.py`.

Les principales étapes sont :

1. Chargement de MobileNetV3Small avec les poids pré-entraînés sur ImageNet.
2. Suppression de sa tête de classification originale.
3. Gel des couches pré-entraînées pour la première phase.
4. Ajout des couches de classification spécifiques aux cinq dénominations.
5. Entraînement de la tête de classification (*Feature Extraction*).
6. Fine-tuning des dernières couches du réseau.

Les meilleurs modèles obtenus au cours des différentes phases sont sauvegardés au format `.keras`.

## 7. Résultats expérimentaux

### Version 1

La première expérimentation a obtenu les résultats suivants sur son ensemble de test :

| Indicateur | Résultat |
|---|---:|
| Images de test | 50 |
| Prédictions correctes | 50 |
| Prédictions incorrectes | 0 |
| Accuracy | **100 %** |

Les cinq classes ont obtenu des scores de précision, de rappel et de F1-score de 100 % sur cet ensemble de test.

### Version 2

La deuxième expérimentation a obtenu les résultats suivants :

| Indicateur | Résultat |
|---|---:|
| Images de test | 50 |
| Prédictions correctes | 48 |
| Prédictions incorrectes | 2 |
| Accuracy | **96,00 %** |
| Precision macro | 96,18 % |
| Recall macro | 96,00 % |
| F1-score macro | 95,99 % |

#### Rapport de classification

| Classe | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 500 FCFA | 100 % | 100 % | 100 % |
| 1 000 FCFA | 90 % | 90 % | 90 % |
| 2 000 FCFA | 100 % | 90 % | 94,74 % |
| 5 000 FCFA | 100 % | 100 % | 100 % |
| 10 000 FCFA | 90,91 % | 100 % | 95,24 % |

#### Matrice de confusion

| Classe réelle / prédite | 500 | 1 000 | 2 000 | 5 000 | 10 000 |
|---|---:|---:|---:|---:|---:|
| 500 | 10 | 0 | 0 | 0 | 0 |
| 1 000 | 0 | 9 | 0 | 0 | 1 |
| 2 000 | 0 | 1 | 9 | 0 | 0 |
| 5 000 | 0 | 0 | 0 | 10 | 0 |
| 10 000 | 0 | 0 | 0 | 0 | 10 |

Les deux erreurs concernent :

- un billet de 1 000 FCFA classé comme un billet de 10 000 FCFA ;
- un billet de 2 000 FCFA classé comme un billet de 1 000 FCFA.

Les rapports détaillés, les matrices de confusion et les historiques d'entraînement sont disponibles dans le répertoire `results/`.

### Interprétation

Les résultats montrent que le modèle apprend à distinguer les cinq catégories sur les images des ensembles de test utilisés.

Cependant, les performances obtenues ne suffisent pas à démontrer une généralisation fiable à tous les billets physiques et à toutes les conditions de prise de vue.

En particulier, plusieurs photographies d'un même billet physique ou des images très similaires peuvent se retrouver dans plusieurs ensembles. Cette situation peut favoriser une évaluation optimiste des performances.

Les résultats des deux versions doivent donc être interprétés en tenant compte de la composition et de la diversité des données utilisées.

## 8. Prédiction sur une nouvelle image

Le projet dispose d'un script de prédiction dans `src/predict.py`.

La commande est :

```bash
python3 src/predict.py chemin/vers/photo.jpg
```

Le programme :

1. Vérifie l'existence de l'image.
2. Charge le modèle fine-tuné de la version 2.
3. Charge l'image en RGB et la redimensionne en 224 × 224 pixels.
4. Effectue la prédiction.
5. Identifie la classe ayant le score Softmax maximal.
6. Compare le score au seuil de confiance configuré.

Le seuil actuellement utilisé est de 80 %.

- Si le score est supérieur ou égal à 80 %, le programme affiche la dénomination prédite.
- Si le score est inférieur à 80 %, il demande de reprendre la photographie.

**Important :** ce seuil est une règle de décision heuristique. Il ne constitue pas une garantie de justesse. Le modèle peut produire une prédiction erronée avec un score élevé, notamment sur une image qui ne représente pas un billet ou qui diffère fortement des images d'entraînement.

## 9. Limites identifiées

Plusieurs limites doivent être prises en compte :

- Le dataset reste de taille réduite : 150 images par version.
- La diversité des billets physiques représentés est limitée.
- Des images d'un même billet physique ou très similaires peuvent se retrouver dans les ensembles d'entraînement et de test.
- Les conditions de prise de vue des nouvelles images peuvent différer de celles du dataset.
- Le modèle est un classificateur fermé à cinq classes : il ne possède pas de véritable classe « objet inconnu ».
- Le seuil Softmax ne constitue pas, à lui seul, un mécanisme fiable de détection des images hors distribution (*Out-of-Distribution*).

Des essais sur des photographies externes ont notamment montré que certaines coupures pouvaient être mal classées avec un score élevé.

Ces observations soulignent la nécessité de distinguer les performances mesurées sur le dataset de test et la capacité réelle à reconnaître des billets physiques inconnus.

## 10. Installation et exécution

### Prérequis

- Python 3 ;
- pip ;
- un environnement compatible avec TensorFlow ;
- les fichiers du projet ;
- le modèle entraîné nécessaire à la prédiction.

### Installation

Créer un environnement virtuel depuis la racine du projet :

```bash
python3 -m venv .venv
```

L'activer :

```bash
source .venv/bin/activate
```

Installer les dépendances :

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Vérifier le chargement des données

```bash
python3 src/data_loader.py
```

### Préparer le dataset

```bash
python3 src/prepare_dataset.py
```

Cette commande reconstruit les ensembles `train`, `val` et `test` de la version 2 à partir du contenu de `dataset/version_2/raw/`.

### Entraîner le modèle

```bash
python3 src/train.py
```

### Effectuer le fine-tuning

```bash
python3 src/finetune.py
```

### Évaluer le modèle

```bash
python3 src/evaluate.py
```

### Effectuer une prédiction

```bash
python3 src/predict.py chemin/vers/photo.jpg
```

Les scripts d'entraînement, de fine-tuning, d'évaluation et de prédiction utilisent actuellement les chemins de la version 2 définis dans le code.

**Attention :** la préparation du dataset supprime et reconstruit les répertoires `train`, `val` et `test` de la version 2. Les modèles et résultats déjà enregistrés ne sont pas supprimés par ce script.

## 11. Conclusion

Ce projet a permis de mettre en œuvre un pipeline de classification d'images appliqué à la reconnaissance de cinq dénominations de billets FCFA.

L'utilisation de TensorFlow/Keras et de MobileNetV3Small a permis de construire un modèle par transfert d'apprentissage, de réaliser deux expérimentations, d'évaluer les résultats et de développer un script de prédiction sur une nouvelle image.

La deuxième expérimentation a obtenu une accuracy de 96 % sur son ensemble de test de 50 images.

Les essais externes ont également mis en évidence certaines limites de généralisation, notamment face à des billets physiques et à des conditions de prise de vue différents.

Ces limites sont prises en compte dans l'interprétation des résultats et dans la présentation du projet.