## Vue d'ensemble des étapes

### Notre plan de réalisation

1. **Environnement Python**
   * Installer et vérifier TensorFlow/Keras et les dépendances. *(Nous commençons ici)*
2. **Préparation du dataset**
   * Photographier les billets, organiser les images et séparer train/validation/test.
3. **Chargement des données**
   * Créer les jeux de données TensorFlow et les transformations.
4. **Construction de MobileNetV3-Small**
   * Charger les poids ImageNet et adapter le classificateur.
5. **Entraînement**
   * Feature Extraction, puis Fine-tuning.
6. **Évaluation**
   * Accuracy, précision, rappel, F1-score et matrice de confusion.
7. **Analyse des erreurs**
   * Examiner et expliquer trois erreurs réelles.
8. **Prédiction**
   * Développer `predire.py`.
9. **Livraison**
   * README, résultats et dépôt GitHub public.
10. **Bonus**
    * Interface Gradio.


# Étape 1: Préparer l'environnement de développement

Nous allons commencer par préparer notre environnement Python

### Créer/Activer l'environnement virtuel

```bash
python3 -m venv ~/.virtualenvs/global_env
```

```bash
source ~/.virtualenvs/global_env/bin/activate
```

### Mets ensuite pip à jour :

```bash
python -m pip install --upgrade pip
```

### Installer les bibliothèques nécessaires


| Bibliothèque | Rôle |
| :--- | :--- |
| **TensorFlow** | Construction et entraînement du réseau neuronal |
| **NumPy** | Manipulation des tableaux numériques |
| **Matplotlib** | Visualisation des courbes d'apprentissage |
| **Seaborn** | Matrice de confusion |
| **Scikit-learn** | Calcul des métriques |
| **Pillow** | Lecture et manipulation des images |
| **tqdm** | Affichage de la progression |

dans requirements.txt
```bash
tensorflow
numpy
matplotlib
seaborn
scikit-learn
pillow
tqdm
```


puis :
```bash
pip install -r requirements.txt
```

## Étape 2 - Constituer le dataset de billets FCFA
```bash
{...}
```

### Répartition que nous réaliserons avec Python

Une fois les 150 photographies réunies et contrôlées, nous automatiserons leur séparation.
Nous allons conserver les trois ensembles :

| Ensemble | Images par catégorie | Total |
| :--- | :---: | :---: |
| Entraînement | 16 | 80 |
| Validation | 4 | 20 |
| Test | 10 | 50 |
| **Total** | **30** | **150** |

* *Nous écrirons prepare_dataset.py pour automatiser cette opération en tenant compte des exemplaires physiques.*

```text
src/prepare_dataset.py
```
```bash
python src/prepare_dataset.py
```
## Prochaine étape : chargement des images avec TensorFlow

* *Nous allons maintenant créer src/data_loader.py*

**Son rôle sera de :**
1. Charger les images depuis version_1/train, version_1/val et version_1/test.
2. Redimensionner chaque image en 224 × 224 pixels.
3. Transformer les images en lots (batches) adaptés à l'entraînement.
4. Associer automatiquement les bonnes étiquettes aux cinq coupures.   

*Nous utiliserons tf.keras.utils.image_dataset_from_directory, qui sait déjà lire les images organisées par dossiers de classes.*

- Création de `src/data_loader.py`
- puis executer le srcipt `python -m src.data_loader`

## Prochaine étape : construire le modèle
- Nous allons maintenant `créer src/model.py`.

Notre architecture sera composée de trois parties :
![architecture du modele utilise](template/architecture_modele.png)

**Comprendre les choix techniques**

Voici pourquoi nous avons choisi ces paramètres :

| Élément | Choix | Justification |
| :--- | :--- | :--- |
| Architecture | MobileNetV3-Small | Réseau léger, adapté aux ressources limitées. |
| `weights` | ImageNet | Exploitation des connaissances préentraînées. |
| `include_top` | False | Remplacement du classificateur ImageNet. |
| `trainable` | False | Gel du réseau pendant la première phase. |
| `GlobalAveragePooling2D` | Oui | Réduction des caractéristiques. |
| `Dropout` | 0.3 | Régularisation pour limiter l'overfitting. |
| `Dense` | 5 neurones | Une sortie par coupure. |
| `softmax` | Activation finale | Production de probabilités par classe. |

## Prochaine étape : créer src/train.py
- Créer le script `src/train.py`
- executer le script `python3 src/train.py`

![analyse resultat train 001](template/analyse_resultat_train01.png)
![analyse resultat train](template/analyse_resultat_train.png)

### Avant de poursuivre : vérifions les courbes d'apprentissage
- Crée `src/plot_history.py` :
![Courbe_apprentissage01.png](template/Courbe_apprentissage01.png)

**Interprétation du graphique**
- Époques 1 à 5 : le modèle apprend rapidement. L'accuracy d'entraînement passe de 32,5 % à 95 %.
- Époques 6 à 10 : l'accuracy de validation atteint 100 %.
- Époques 11 à 25 : les deux courbes se stabilisent à 100 %.

## prochaine étape : fine-tuning

**Cette fois, nous allons :**
- charger le meilleur modèle de la première phase ;
- défiger les 30 dernières couches de MobileNetV3-Small ;
- conserver les couches Batch Normalization gelées ;
- entraîner avec un learning rate de 0.00001 ;
- comparer les performances de validation.

- Créer `src/finetune.py`
- Executer `python3 src/finetune.py`

```text
========== RESULTATS FINE-TUNING ==========
Validation Loss : 0.0622
Validation Accuracy : 1.0000
Validation Accuracy : 100.00%
```
*Nous avons maintenant une raison mesurable de retenir le modèle fine-tuné comme candidat final : sa loss de validation est passée de 0,1670 à 0,0622, tandis que son accuracy reste à 100 %.*

**Autres observations :**
- Les 12 époques ont été exécutées sans déclenchement de l'arrêt anticipé.
- Le modèle conserve 100 % d'accuracy sur les 20 images de validation.
- 24 couches sont effectivement entraînables dans MobileNetV3-Small, et non 30 : certaines des 30 dernières couches sont des couches Batch Normalization que notre script a volontairement gardées gelées.
- Le nombre de paramètres entraînables est passé de 2 885 à 586 085.

## Prochaine étape : l'évaluation finale sur les 50 images de test
Nous allons maintenant évaluer le modèle fine-tuné sur les 50 photos réservées au test.

**Cette fois, nous allons mesurer :**
- l'accuracy globale ;
- la précision (precision) par coupure ;
- le rappel (recall) par coupure ;
- le F1-score ;
- la matrice de confusion.

- Créer `src/evaluate.py`
- executer `python3 src/evaluate.py`
```haproxy
Classes : ['500', '1000', '2000', '5000', '10000']
Nombre de classes : 5

Modèle chargé : models/finetuning_best.keras

========== ACCURACY GLOBALE ==========
Accuracy : 1.0000
Accuracy : 100.00%

========== RAPPORT DE CLASSIFICATION ==========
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
![matice de confusion](template/matice_confusion.png)