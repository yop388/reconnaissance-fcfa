
from pathlib import Path
import tensorflow as tf

from data_loader import load_datasets
from tensorflow.keras.layers import BatchNormalization


# ==========================================
# 1. CONFIGURATION
# ==========================================

EPOCHS = 12
LEARNING_RATE = 0.00001
UNFREEZE_LAYERS = 30

# Chemins propres à l'expérience 2
MODEL_DIR = Path("models/version_2")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_MODEL = MODEL_DIR / "feature_extraction_best.keras"
BEST_MODEL = MODEL_DIR / "finetuning_best.keras"


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

train_ds, val_ds, test_ds, class_names = load_datasets()

print("\nClasses :", class_names)


# ==========================================
# 3. CHARGEMENT DU MODELE PRECEDENT
# ==========================================

model = tf.keras.models.load_model(
    INITIAL_MODEL,
    compile=False
)

print("\nModèle initial chargé avec succès.")


# ==========================================
# 4. DEFIGER CERTAINES COUCHES
# ==========================================

base_model = model.get_layer("MobileNetV3Small")

# Autoriser la modification des paramètres
# du réseau préentraîné.
base_model.trainable = True

# Geler toutes les couches initialement.
for layer in base_model.layers:
    layer.trainable = False

# Défiger uniquement les 30 dernières couches,
# sauf les couches Batch Normalization.
for layer in base_model.layers[-UNFREEZE_LAYERS:]:
    if not isinstance(layer, BatchNormalization):
        layer.trainable = True

print("\n========== FINE-TUNING ==========")
print("Nombre total de couches :", len(base_model.layers))
print("Nombre de couches dégelées :",
      sum(layer.trainable for layer in base_model.layers))

print("\nParamètres entraînables :",
      sum(
          int(tf.size(variable))
          for variable in model.trainable_variables
      ))


# ==========================================
# 5. RECOMPILATION
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 6. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=0.0000001,
        verbose=1
    )
]


# ==========================================
# 7. ENTRAINEMENT
# ==========================================

print("\n========== DEBUT DU FINE-TUNING ==========")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# ==========================================
# 8. EVALUATION SUR VALIDATION
# ==========================================

best_model = tf.keras.models.load_model(
    BEST_MODEL,
    compile=False
)

best_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1
)

print("\n========== RESULTATS FINE-TUNING ==========")
print(f"Validation Loss : {val_loss:.4f}")
print(f"Validation Accuracy : {val_accuracy:.4f}")
print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")

print("\nModèle sauvegardé :", BEST_MODEL)
