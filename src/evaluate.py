
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader import load_datasets


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/version_2/finetuning_best.keras"

RESULTS_DIR = Path("results/version_2")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DU DATASET
# ==========================================

_, _, test_ds, class_names = load_datasets()

print("\n========== DATASET VERSION 2 ==========")
print("Classes :", class_names)
print("Nombre de classes :", len(class_names))


# ==========================================
# 3. CHARGEMENT DU MODELE FINAL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("\nModèle chargé :", MODEL_PATH)


# ==========================================
# 4. PREDICTIONS SUR LE TEST
# ==========================================

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ==========================================
# 5. METRIQUES GLOBALES
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

correct_predictions = int(np.sum(y_true == y_pred))
total_predictions = len(y_true)

print("\n========== ACCURACY GLOBALE ==========")
print("Images évaluées :", total_predictions)
print("Prédictions correctes :", correct_predictions)
print("Prédictions incorrectes :", total_predictions - correct_predictions)
print(f"Accuracy : {accuracy:.4f}")
print(f"Accuracy : {accuracy * 100:.2f}%")


# ==========================================
# 6. RAPPORT DE CLASSIFICATION
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\n========== RAPPORT DE CLASSIFICATION ==========")
print(report)

with open(
    RESULTS_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report)


# ==========================================
# 7. MATRICE DE CONFUSION
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

print("\n========== MATRICE DE CONFUSION ==========")
print(cm)

# Sauvegarde au format CSV
cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv(
    RESULTS_DIR / "confusion_matrix.csv"
)

# Visualisation
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Matrice de confusion - MobileNetV3-Small - Version 2")
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=150
)

plt.show()
plt.close(fig)


# ==========================================
# 8. SAUVEGARDE DES PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "classe_reelle": [
        class_names[i] for i in y_true
    ],
    "classe_predite": [
        class_names[i] for i in y_pred
    ],
    "correct": y_true == y_pred
})

predictions_df.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)


# ==========================================
# 9. BILAN FINAL
# ==========================================

print("\n========== EVALUATION TERMINEE ==========")
print("Accuracy :", f"{accuracy * 100:.2f}%")
print("Résultats sauvegardés dans :", RESULTS_DIR)
