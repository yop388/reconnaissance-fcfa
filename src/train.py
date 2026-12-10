
from pathlib import Path
import csv
import tensorflow as tf

from data_loader import load_datasets
from model import build_model


# ==========================================
# 1. CONFIGURATION
# ==========================================

EPOCHS = 25
LEARNING_RATE = 0.001

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "feature_extraction_best.keras"
HISTORY_PATH = Path("results") / "training_history.csv"

HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

train_ds, val_ds, test_ds, class_names = load_datasets()

print("\n========== CONFIGURATION ==========")
print("Classes :", class_names)
print("Nombre de classes :", len(class_names))
print("Nombre d'images d'entraînement : 80")
print("Nombre d'images de validation : 20")


# ==========================================
# 3. CONSTRUCTION DU MODELE
# ==========================================

model = build_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== MODELE ==========")
model.summary()


# ==========================================
# 4. CALLBACKS
# ==========================================

callbacks = [

    # Sauvegarde le modèle ayant la meilleure
    # performance sur les données de validation.
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    # Arrête l'entraînement si la validation
    # ne s'améliore plus après 6 epochs.
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),

    # Diminue le learning rate lorsque la
    # progression sur la validation stagne.
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        min_lr=0.000001,
        verbose=1
    )
]


# ==========================================
# 5. ENTRAINEMENT
# ==========================================

print("\n========== DEBUT DE L'ENTRAINEMENT ==========")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# ==========================================
# 6. SAUVEGARDE DE L'HISTORIQUE
# ==========================================

with open(HISTORY_PATH, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "accuracy",
        "val_accuracy",
        "loss",
        "val_loss"
    ])

    for i in range(len(history.history["loss"])):
        writer.writerow([
            i + 1,
            history.history["accuracy"][i],
            history.history["val_accuracy"][i],
            history.history["loss"][i],
            history.history["val_loss"][i]
        ])


# ==========================================
# 7. EVALUATION SUR LA VALIDATION
# ==========================================

print("\n========== MEILLEUR MODELE ==========")

best_model = tf.keras.models.load_model(
    str(BEST_MODEL_PATH)
)

val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1
)

print("\n========== RESULTATS ==========")
print(f"Validation Loss     : {val_loss:.4f}")
print(f"Validation Accuracy : {val_accuracy:.4f}")
print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")

print("\nModèle sauvegardé :", BEST_MODEL_PATH)
print("Historique sauvegardé :", HISTORY_PATH)
print("\nPremière phase d'entraînement terminée !")
