# reconnaissance-fcfa

## 1. Architecture technologique retenue

| Technologie | Rôle | Statut |
| :--- | :--- | :--- |
| **TensorFlow / Keras** | Framework Deep Learning | `Retenu` |
| **MobileNetV3-Small** | Architecture CNN légère pré-entraînée sur ImageNet | Modèle de base |

### Outils complémentaires

* **NumPy** : manipulation des données.
* **Matplotlib / Seaborn** : visualisation.
* **Scikit-learn** : métriques et matrice de confusion.
* **Pillow** : manipulation des photographies.
* **Gradio** : interface facultative.
* **Git / GitHub** : versionnement et livraison.


## 2. Architecture définitive du projet

Je te propose cette organisation :

```text
reconnaissance-fcfa/
│
├── dataset/
│   ├── raw/
│   ├── train/
│   ├── val/
│   └── test/
│
├── models/
│   └── best_model.keras
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── prepare_dataset.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── error_analysis/
│
├── predire.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```
Nous allons conserver les trois ensembles :

| Ensemble | Images par catégorie | Total |
| :--- | :---: | :---: |
| Entraînement | 16 | 80 |
| Validation | 4 | 20 |
| Test | 10 | 50 |
| **Total** | **30** | **150** |

