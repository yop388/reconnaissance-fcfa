# Journal technique – Projet de reconnaissance des billets FCFA

## 1. Vue d'ensemble du projet

### 1.1. Objectif

L'objectif du projet est de développer un système de classification d'images capable de reconnaître automatiquement cinq coupures de billets en francs CFA (XOF) à partir d'une photographie :

- 500 FCFA ;
- 1 000 FCFA ;
- 2 000 FCFA ;
- 5 000 FCFA ;
- 10 000 FCFA.

Le système utilise un réseau de neurones convolutif pré-entraîné, adapté à la reconnaissance des cinq catégories par transfert d'apprentissage (*Transfer Learning*).

Deux versions successives du dataset ont été constituées afin d'effectuer deux expérimentations et d'observer le comportement du modèle sur différents ensembles d'images.

### 1.2. Plan de réalisation

1. Préparation de l'environnement Python.
2. Constitution du premier dataset.
3. Préparation et chargement des images.
4. Construction de MobileNetV3Small.
5. Entraînement par Feature Extraction.
6. Fine-tuning du réseau.
7. Évaluation et analyse des erreurs.
8. Constitution d'un deuxième dataset.
9. Réalisation d'une deuxième expérimentation.
10. Tests de prédiction sur des photographies externes.
11. Documentation et préparation de la livraison.

---

# PARTIE I – PREMIÈRE EXPÉRIMENTATION : DATASET VERSION 1

## 2. Préparation de l'environnement de développement

### 2.1. Création de l'environnement virtuel

Un environnement virtuel Python a été utilisé afin d'isoler les dépendances du projet.

Création :

```bash
python3 -m venv ~/.virtualenvs/global_env
```

Activation :

```bash
source ~/.virtualenvs/global_env/bin/activate
```

Mise à jour de pip :

```bash
python -m pip install --upgrade pip
```

### 2.2. Installation des bibliothèques

Les bibliothèques utilisées sont :

| Bibliothèque | Rôle |
|---|---|
| TensorFlow / Keras | Construction et entraînement du réseau neuronal |
| NumPy | Manipulation des tableaux numériques |
| Matplotlib | Visualisation des courbes d'apprentissage |
| Seaborn | Visualisation des matrices de confusion |
| Scikit-learn | Calcul des métriques de classification |
| Pillow | Lecture et manipulation des images |
| tqdm | Affichage de la progression |

Le fichier `requirements.txt` contient :

```text
tensorflow
numpy
matplotlib
seaborn
scikit-learn
pillow
tqdm
```

Installation :

```bash
pip install -r requirements.txt
```

### 2.3. Environnement matériel

Le développement et les expérimentations ont été réalisés sur un ordinateur équipé de :

- Processeur Intel Core i5-3380M ;
- système Kali Linux ;
- environnement Python virtuel ;
- TensorFlow / Keras.

Aucun GPU CUDA exploitable n'étant disponible dans cet environnement, les calculs ont été effectués sur CPU.

Un avertissement CUDA `cuInit error 303` a été observé pendant certaines exécutions. Il n'a pas empêché les opérations de chargement, d'entraînement ou de prédiction de s'effectuer.

---

## 3. Constitution du dataset version 1

### 3.1. Collecte des images

La première version du dataset a été constituée à partir de photographies personnelles.

Un billet physique a été utilisé pour chacune des cinq coupures, avec 30 photographies par catégorie.

| Coupure | Nombre de photographies |
|---|---:|
| 500 FCFA | 30 |
| 1 000 FCFA | 30 |
| 2 000 FCFA | 30 |
| 5 000 FCFA | 30 |
| 10 000 FCFA | 30 |
| **Total** | **150** |

### 3.2. Répartition des données

Les 150 images ont été réparties en trois ensembles :

| Ensemble | Images par classe | Total |
|---|---:|---:|
| Entraînement | 16 | 80 |
| Validation | 4 | 20 |
| Test | 10 | 50 |
| **Total** | **30** | **150** |

Cette répartition permet de disposer d'un ensemble d'entraînement, d'un ensemble de validation et d'un ensemble de test indépendant au niveau des fichiers image.

**Limite méthodologique :** les trois ensembles contiennent des photographies des mêmes cinq billets physiques. Le modèle peut donc retrouver dans les images de test des caractéristiques propres aux exemplaires déjà représentés pendant l'entraînement. Les résultats ne démontrent pas une généralisation à de nouveaux billets physiques.

### 3.3. Préparation des données

Le script `src/prepare_dataset.py` a été utilisé pour organiser les images et automatiser leur séparation.

La structure obtenue est :

```text
dataset/
└── version_1/
    ├── raw/
    │   ├── 500/
    │   ├── 1000/
    │   ├── 2000/
    │   ├── 5000/
    │   └── 10000/
    │
    ├── train/
    ├── val/
    └── test/
```

---

## 4. Chargement des données avec TensorFlow

Le fichier `src/data_loader.py` a été créé pour charger les images et construire les jeux de données TensorFlow.

La fonction utilisée est :

```python
tf.keras.utils.image_dataset_from_directory()
```

Les principaux paramètres de cette première expérimentation sont :

| Paramètre | Valeur |
|---|---|
| Taille des images | 224 × 224 |
| Canaux | RGB |
| Taille du batch | 8 |
| Nombre de classes | 5 |
| Type des labels | Entiers |
| Préchargement | `tf.data.AUTOTUNE` |

L'ordre des classes est défini explicitement :

```python
CLASS_NAMES = [
    "500",
    "1000",
    "2000",
    "5000",
    "10000"
]
```

Cet ordre est important, car il établit la correspondance entre les indices de sortie du modèle et les différentes coupures.

Le préchargement avec `prefetch()` permet de préparer les lots suivants pendant le traitement du lot courant.

---

## 5. Construction du modèle MobileNetV3Small

Le fichier `src/model.py` définit l'architecture du réseau.

### 5.1. Choix de l'architecture

MobileNetV3Small a été retenu pour sa conception légère et son intérêt pour les applications nécessitant un coût de calcul relativement limité.

Le modèle utilise les poids pré-entraînés sur ImageNet :

```python
base_model = MobileNetV3Small(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
    include_preprocessing=True
)
```

### 5.2. Architecture retenue

L'architecture finale est constituée de deux grandes parties :

1. Un extracteur de caractéristiques MobileNetV3Small.
2. Une tête de classification adaptée aux cinq coupures.

| Élément | Choix | Justification |
|---|---|---|
| Architecture | MobileNetV3Small | Réseau convolutif léger |
| `weights` | ImageNet | Exploitation des connaissances pré-entraînées |
| `include_top` | False | Suppression du classificateur ImageNet |
| `trainable` | False initialement | Gel des couches pré-entraînées |
| GlobalAveragePooling2D | Oui | Réduction des cartes de caractéristiques |
| Dropout | 0,3 | Régularisation |
| Dense | 5 neurones | Une sortie par coupure |
| Softmax | Activation finale | Scores de classification par classe |

L'architecture est représentée dans :

`template/architecture_modele.png`

---

## 6. Première phase d'entraînement : Feature Extraction

La première phase consiste à entraîner uniquement la tête de classification.

Les couches de MobileNetV3Small sont gelées :

```python
base_model.trainable = False
```

Les caractéristiques visuelles sont extraites par le réseau pré-entraîné, tandis que les nouvelles couches apprennent à distinguer les cinq catégories de billets.

### 6.1. Paramètres d'entraînement

Le script utilisé est `src/train.py`.

Les paramètres de cette phase comprennent :

- Nombre maximal d'époques : 25 ;
- optimiseur : Adam ;
- learning rate initial : 0,001 ;
- fonction de perte : `sparse_categorical_crossentropy` ;
- métrique : accuracy ;
- sauvegarde du meilleur modèle selon la perte de validation ;
- EarlyStopping ;
- ReduceLROnPlateau.

Les résultats graphiques de cette phase ont été conservés dans le répertoire `results/`.

### 6.2. Interprétation des courbes

Les courbes d'apprentissage permettent de suivre l'évolution de l'accuracy et de la loss pendant l'entraînement.

Les observations consignées lors de cette première expérience sont :

- Les premières époques montrent une progression rapide de l'accuracy d'entraînement.
- L'accuracy de validation atteint 100 % au cours de l'apprentissage.
- Les performances finissent par se stabiliser sur les ensembles utilisés.

Les visualisations sont notamment disponibles dans :

- `template/analyse_resultat_train.png`
- `template/analyse_resultat_train01.png`
- `template/Courbe_apprentissage01.png`

Les historiques et les courbes sont également conservés dans `results/`.

---

## 7. Deuxième phase d'entraînement : Fine-tuning

Après la première phase, le meilleur modèle est chargé pour adapter davantage MobileNetV3Small à la reconnaissance des billets.

### 7.1. Stratégie retenue

Le fine-tuning consiste à déverrouiller les 30 dernières couches du réseau, tout en maintenant les couches BatchNormalization gelées.

Les paramètres utilisés comprennent :

| Paramètre | Valeur |
|---|---:|
| Nombre maximal d'époques | 12 |
| Learning rate | 0,00001 |
| Couches ciblées pour le dégel | 30 dernières |
| Couches BatchNormalization | Gelées |
| Optimiseur | Adam |
| Fonction de perte | Sparse Categorical Crossentropy |

Bien que 30 couches aient été ciblées, 24 couches étaient effectivement entraînables après exclusion des couches BatchNormalization.

### 7.2. Résultats consignés

Les résultats enregistrés dans cette première expérimentation sont :

```text
========== RESULTATS FINE-TUNING ==========

Validation Loss : 0.0622
Validation Accuracy : 1.0000
Validation Accuracy : 100.00%
```

Autres observations consignées :

- Les 12 époques ont été exécutées sans déclenchement de l'arrêt anticipé.
- Le modèle conserve 100 % d'accuracy sur les 20 images de validation.
- Le nombre de paramètres entraînables est passé de 2 885 à 586 085.

La perte de validation rapportée est passée de 0,1670 à 0,0622 entre les deux phases, tandis que l'accuracy de validation est restée à 100 %.

Le modèle fine-tuné a été retenu pour l'évaluation finale.

---

## 8. Évaluation finale de la version 1

L'évaluation a été effectuée sur les 50 images réservées au test.

Les métriques calculées sont :

- Accuracy ;
- précision (*Precision*) ;
- rappel (*Recall*) ;
- F1-score ;
- matrice de confusion.

### 8.1. Résultat global

```text
========== ACCURACY GLOBALE ==========

Accuracy : 1.0000
Accuracy : 100.00%
```

Les 50 images de test ont été correctement classifiées.

### 8.2. Rapport de classification

```text
              precision    recall  f1-score   support

         500     1.0000    1.0000    1.0000        10
        1000     1.0000    1.0000    1.0000        10
        2000     1.0000    1.0000    1.0000        10
        5000     1.0000    1.0000    1.0000        10
       10000     1.0000    1.0000    1.0000        10

    accuracy                         1.0000        50
   macro avg     1.0000    1.0000    1.0000        50
weighted avg     1.0000    1.0000    1.0000        50
```

### 8.3. Matrice de confusion

La matrice de confusion de cette expérimentation est conservée dans :

`results/confusion_matrix.png`

La matrice est diagonale : les 50 images ont été correctement classifiées.

### 8.4. Interprétation et limite

Le résultat de 100 % montre que le modèle a correctement classifié toutes les images du jeu de test de cette expérimentation.

Cependant, il doit être interprété avec prudence : les images proviennent des mêmes cinq billets physiques que ceux représentés dans les ensembles d'entraînement et de validation.

Ce résultat ne doit donc pas être assimilé à une reconnaissance parfaite de nouveaux billets physiques.

---

# PARTIE II – DEUXIÈME EXPÉRIMENTATION : DATASET VERSION 2

## 9. Motivation de la deuxième expérimentation

Après la première évaluation, une deuxième expérimentation a été envisagée pour travailler avec un ensemble d'images provenant de sources différentes.

L'objectif était de disposer d'une autre base d'images afin d'observer le comportement du modèle sur une nouvelle constitution du dataset.

Le modèle MobileNetV3Small et les grandes lignes du pipeline ont été conservés pour rendre les deux expérimentations comparables.

## 10. Constitution du dataset version 2

### 10.1. Source des images

La deuxième version utilise notamment le dataset public **XOF Money Recognition**, publié par Beetho sur Roboflow Universe.

Page du dataset :

[Roboflow Universe – XOF Money Recognition](https://universe.roboflow.com/beetho-argt8/xof-money-recognition)

Licence annoncée sur la page consultée : CC BY 4.0.

Des photographies personnelles ont également été utilisées pour compléter la classe 10 000 FCFA, qui ne disposait pas d'un nombre suffisant d'images dans la sélection téléchargée.

Les images ont été sélectionnées et organisées manuellement afin de constituer cinq classes de 30 images chacune.

### 10.2. Structure du dataset

```text
dataset/
└── version_2/
    ├── raw/
    │   ├── 500/
    │   ├── 1000/
    │   ├── 2000/
    │   ├── 5000/
    │   └── 10000/
    │
    ├── train/
    │   ├── 500/
    │   ├── 1000/
    │   ├── 2000/
    │   ├── 5000/
    │   └── 10000/
    │
    ├── val/
    │
    └── test/
```

### 10.3. Répartition des images

La même répartition a été conservée :

| Ensemble | Images par classe | Total |
|---|---:|---:|
| Entraînement | 16 | 80 |
| Validation | 4 | 20 |
| Test | 10 | 50 |
| **Total** | **30** | **150** |

Le script de préparation a été adapté pour utiliser :

```python
RAW_DIR = Path("../dataset/version_2/raw")
OUTPUT_DIR = Path("../dataset/version_2")
```

Le script conserve les paramètres de séparation :

```python
TRAIN_COUNT = 16
VAL_COUNT = 4
TEST_COUNT = 10
SEED = 42
```

### 10.4. Vérification de la préparation

L'exécution du script a produit :

```text
500 FCFA : Train=16, Val=4, Test=10
1000 FCFA : Train=16, Val=4, Test=10
2000 FCFA : Train=16, Val=4, Test=10
5000 FCFA : Train=16, Val=4, Test=10
10000 FCFA : Train=16, Val=4, Test=10

Préparation du dataset terminée !
```

Le dataset version 2 contient donc :

- 80 images d'entraînement ;
- 20 images de validation ;
- 50 images de test.

### 10.5. Limite concernant les images sources

Même si cette version intègre des images issues d'une source publique et des photographies personnelles, la diversité des billets physiques représentés demeure limitée.

Des images provenant d'un même exemplaire physique ou présentant des similitudes importantes peuvent se retrouver dans plusieurs ensembles après séparation.

Il faut donc rester prudent lors de l'interprétation des résultats de test.

---

## 11. Adaptation du chargement des données

Le fichier `src/data_loader.py` a été adapté pour utiliser le dataset version 2.

La configuration actuelle est :

```python
DATA_DIR = "dataset/version_2"

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42
```

L'ordre des classes reste inchangé :

```python
CLASS_NAMES = [
    "500",
    "1000",
    "2000",
    "5000",
    "10000"
]
```

La fonction `count_images()` a également été ajoutée pour compter directement les images présentes dans les répertoires.

La vérification du chargement a confirmé :

```text
Found 80 files belonging to 5 classes.
Found 20 files belonging to 5 classes.
Found 50 files belonging to 5 classes.
```

Les dimensions d'un batch sont :

```text
images : (8, 224, 224, 3)
labels : (8,)
```

Les données sont correctement chargées.

---

## 12. Entraînement de la version 2

La même architecture MobileNetV3Small a été conservée.

Les scripts ont été adaptés pour isoler les modèles et les résultats de cette deuxième expérimentation.

### 12.1. Organisation des sorties

Les modèles de la version 2 sont enregistrés dans :

```text
models/version_2/
├── feature_extraction_best.keras
└── finetuning_best.keras
```

Les résultats sont enregistrés dans :

```text
results/version_2/
├── training_history.csv
├── classification_report.txt
├── confusion_matrix.csv
└── confusion_matrix.png
```

### 12.2. Feature Extraction

Les principaux paramètres utilisés sont :

| Paramètre | Valeur |
|---|---:|
| Nombre maximal d'époques | 25 |
| Learning rate initial | 0,001 |
| Batch size | 8 |
| Dropout | 0,3 |
| Optimiseur | Adam |
| Fonction de perte | Sparse Categorical Crossentropy |

Le meilleur modèle est sauvegardé selon la perte de validation.

Les observations issues de l'entraînement :

- L'accuracy d'entraînement atteint 100 % au cours de l'apprentissage.
- L'accuracy de validation atteint 95 % vers la fin de l'entraînement.
- La meilleure perte de validation rapportée est d'environ 0,2386 à l'époque 24.

### 12.3. Fine-tuning

Le meilleur modèle issu de la première phase est chargé.

La stratégie consiste à déverrouiller les 30 dernières couches de MobileNetV3Small, tout en conservant les couches BatchNormalization gelées.

Paramètres :

| Paramètre | Valeur |
|---|---:|
| Nombre maximal d'époques | 12 |
| Learning rate | 0,00001 |
| Couches ciblées | 30 dernières |
| Couches BatchNormalization | Gelées |
| Optimiseur | Adam |
| Fonction de perte | Sparse Categorical Crossentropy |

Observations :

- L'accuracy d'entraînement reste à 100 % pendant les 12 époques.
- L'accuracy de validation reste à 95 %.
- La perte de validation diminue de 0,2245 à 0,1461.

Le modèle retenu est :

`models/version_2/finetuning_best.keras`

---

## 13. Évaluation finale de la version 2

L'évaluation a été effectuée sur les 50 images du jeu de test.

### 13.1. Accuracy globale

```text
Accuracy : 0.9600
Accuracy : 96.00%
```

Le modèle a correctement classifié 48 images sur 50.

Deux prédictions sont incorrectes.

### 13.2. Rapport de classification

| Classe | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 500 FCFA | 100 % | 100 % | 100 % | 10 |
| 1 000 FCFA | 90 % | 90 % | 90 % | 10 |
| 2 000 FCFA | 100 % | 90 % | 94,74 % | 10 |
| 5 000 FCFA | 100 % | 100 % | 100 % | 10 |
| 10 000 FCFA | 90,91 % | 100 % | 95,24 % | 10 |
| **Macro moyenne** | **96,18 %** | **96,00 %** | **95,99 %** | **50** |

### 13.3. Matrice de confusion

L'ordre des classes est :

```text
500, 1000, 2000, 5000, 10000
```

Matrice obtenue :

```text
[[10, 0, 0, 0, 0],
 [ 0, 9, 0, 0, 1],
 [ 0, 1, 9, 0, 0],
 [ 0, 0, 0,10, 0],
 [ 0, 0, 0, 0,10]]
```

Deux erreurs ont été observées :

1. Une image de 1 000 FCFA a été classifiée comme 10 000 FCFA.
2. Une image de 2 000 FCFA a été classifiée comme 1 000 FCFA.

Les fichiers de résultats sont conservés dans :

`results/version_2/`

---

## 14. Comparaison des deux expérimentations

| Indicateur | Version 1 | Version 2 |
|---|---:|---:|
| Nombre total d'images | 150 | 150 |
| Images d'entraînement | 80 | 80 |
| Images de validation | 20 | 20 |
| Images de test | 50 | 50 |
| Accuracy sur le test | 100 % | 96 % |
| Prédictions correctes | 50/50 | 48/50 |
| Prédictions incorrectes | 0 | 2 |

### Interprétation

La version 1 obtient une accuracy de 100 %, tandis que la version 2 obtient 96 %.

Il ne faut cependant pas conclure que le premier modèle est nécessairement meilleur.

Les deux expérimentations reposent sur des constitutions différentes des données, et la diversité des billets physiques reste limitée.

La comparaison permet surtout d'observer que les performances du modèle dépendent de la composition du dataset et des caractéristiques des images utilisées.

---

# PARTIE III – PRÉDICTION ET ANALYSE DES LIMITES

## 15. Développement du script de prédiction

Un script de prédiction a été développé dans :

`src/predict.py`

Un point d'entrée est également disponible à la racine du projet :

`predire.py`

Le modèle utilisé pour les prédictions est celui de la version 2 :

```python
MODEL_PATH = Path(
    "models/version_2/finetuning_best.keras"
)
```

### 15.1. Fonctionnement

Le script effectue les opérations suivantes :

1. Vérification de l'existence du fichier image.
2. Vérification de l'existence du modèle.
3. Chargement du modèle entraîné.
4. Chargement de l'image en RGB.
5. Redimensionnement en 224 × 224 pixels.
6. Conversion en tableau NumPy.
7. Ajout de la dimension batch.
8. Exécution de la prédiction.
9. Identification de la classe ayant le score le plus élevé.
10. Application du seuil de confiance.

### 15.2. Seuil de confiance

Le seuil retenu est :

```python
CONFIDENCE_THRESHOLD = 80.0
```

La règle de décision est :

- Score supérieur ou égal à 80 % : afficher la coupure prédite.
- Score inférieur à 80 % : afficher « Reprends la photo ».

Ce seuil est une règle heuristique basée sur le score Softmax maximal. Il ne garantit pas la justesse de la prédiction et ne constitue pas un véritable mécanisme de détection des objets inconnus.

### 15.3. Utilisation

Depuis la racine du projet :

```bash
python3 predire.py chemin/vers/photo.jpg
```

Exemple :

```bash
python3 predire.py photo.jpg
```

---

## 16. Essais sur des photographies externes

Après l'évaluation sur le jeu de test, des essais supplémentaires ont été réalisés avec des images qui n'appartenaient pas au dataset d'entraînement.

L'objectif était d'observer le comportement du modèle sur des photographies provenant d'autres prises de vue.

### 16.1. Observations

Les essais ont notamment montré les comportements suivants :

| Image testée | Résultat observé | Décision avec le seuil |
|---|---|---|
| Pièce de 500 FCFA | Prédiction 10 000 FCFA, score 80,66 % | Prédiction acceptée à 85 %, refusée à 80 % ? |
| Billet de 2 000 FCFA – image 1 | Score maximal 80,86 % | Acceptée avec le seuil de 80 % |
| Billet de 2 000 FCFA – image 2 | Prédiction 10 000 FCFA, score 93,72 % | Prédiction acceptée |
| Billet de 1 000 FCFA | Prédiction 1 000 FCFA, score 99,71 % | Prédiction acceptée |
| Billet de 5 000 FCFA | Prédiction 10 000 FCFA, score 86,58 % | Prédiction acceptée |
| Billet de 500 FCFA – essai ultérieur | Score maximal 73,60 % | Reprise de la photo demandée |

**Note :** le seuil a été modifié au cours des essais. Le script actuellement retenu utilise 80 %. Les résultats des premiers essais effectués avec un seuil de 85 % doivent donc être interprétés selon ce réglage historique.

### 16.2. Analyse des observations

Ces essais ont révélé plusieurs limites :

- Une image peut être correctement classifiée avec un score élevé.
- Une image peut être mal classifiée avec un score élevé.
- Une image appartenant réellement à une classe connue peut être refusée si son score est inférieur au seuil.
- Un objet ne correspondant à aucune des cinq classes, comme une pièce de monnaie, peut être forcé dans l'une des cinq catégories.

Le modèle est un classificateur à cinq classes. Il choisit toujours une classe parmi les cinq sorties disponibles, même lorsque l'image ne représente pas un billet reconnu.

Le seuil de confiance permet de rejeter certaines prédictions peu convaincantes, mais ne résout pas à lui seul le problème des images hors distribution (*Out-of-Distribution*).

### 16.3. Limites générales du projet

Les principales limites identifiées sont :

1. Taille réduite du dataset : 150 images par version.
2. Diversité limitée des billets physiques.
3. Risque de similitudes entre les images des différents ensembles.
4. Sensibilité possible aux conditions de prise de vue.
5. Absence d'une classe dédiée aux objets inconnus.
6. Scores Softmax qui ne sont pas nécessairement calibrés.

Ces limites doivent être prises en compte avant toute utilisation dans un contexte réel de reconnaissance de billets.

---

# PARTIE IV – ÉTAT FINAL DU PROJET

## 17. Organisation des fichiers

Les principaux éléments du projet sont organisés ainsi :

```text
reconnaissance-fcfa/
│
├── dataset/
│   ├── version_1/
│   └── version_2/
│
├── models/
│   ├── best_model.keras
│   ├── feature_extraction_best.keras
│   ├── finetuning_best.keras
│   └── version_2/
│       ├── feature_extraction_best.keras
│       └── finetuning_best.keras
│
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── training_history.csv
│   ├── test_predictions.csv
│   └── version_2/
│       ├── classification_report.txt
│       ├── confusion_matrix.csv
│       ├── confusion_matrix.png
│       └── training_history.csv
│
├── src/
│   ├── __init__.py
│   ├── check_dataset.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── finetune.py
│   ├── model.py
│   ├── plot_history.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   └── train.py
│
├── template/
├── predire.py
├── app.py
├── verification.py
├── requirements.txt
├── README.md
└── mise_en_place.md
```

Les fichiers `models/` et `results/` à la racine conservent les artefacts historiques de la version 1. Les artefacts de la version 2 sont rangés dans leurs sous-répertoires.

## 18. Commandes principales

Activer l'environnement :

```bash
source ~/.virtualenvs/global_env/bin/activate
```

Vérifier le chargement des données :

```bash
python3 src/data_loader.py
```

Lancer l'entraînement de la version 2 :

```bash
python3 src/train.py
```

Lancer le fine-tuning :

```bash
python3 src/finetune.py
```

Évaluer le modèle :

```bash
python3 src/evaluate.py
```

Effectuer une prédiction :

```bash
python3 predire.py photo.jpg
```

**Attention :** les scripts d'entraînement, de fine-tuning et d'évaluation pointent actuellement vers `dataset/version_2` et `models/version_2`. Les commandes ci-dessus relancent donc la deuxième expérimentation, et non automatiquement la première.

## 19. Bilan

Ce projet a permis de réaliser un pipeline de Deep Learning consacré à la reconnaissance de cinq coupures de billets FCFA.

Les travaux ont porté sur :

- la constitution et la préparation de deux datasets ;
- l'utilisation de TensorFlow/Keras ;
- l'adaptation de MobileNetV3Small par transfert d'apprentissage ;
- l'entraînement en Feature Extraction ;
- le Fine-tuning ;
- l'évaluation à l'aide de métriques de classification ;
- l'analyse des matrices de confusion ;
- la réalisation de prédictions sur de nouvelles photographies.

Les résultats obtenus sont de 100 % sur le jeu de test de la version 1 et de 96 % sur celui de la version 2.

Les essais sur des photographies externes ont toutefois mis en évidence des erreurs de classification et des limites de généralisation. Cette distinction entre les performances expérimentales et le comportement sur de nouvelles images constitue un élément important du bilan technique du projet.