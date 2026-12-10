
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

# Ordre identique à celui utilisé pendant l'entraînement
CLASS_NAMES = ["500", "1000", "2000", "5000", "10000"]

MODEL_PATH = Path("models/version_2/finetuning_best.keras")
IMG_SIZE = (224, 224)

# Seuil minimal de confiance
CONFIDENCE_THRESHOLD = 80.0


def predict_banknote(image_path):

    image_path = Path(image_path)

    # Vérification de l'image
    if not image_path.is_file():
        print("Erreur : image introuvable.")
        return

    # Vérification du modèle
    if not MODEL_PATH.is_file():
        print("Erreur : modèle introuvable.")
        return

    # Chargement du modèle
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Chargement et préparation de l'image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE,
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Prédiction
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = np.argmax(predictions)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = predictions[predicted_index] * 100

    print("\n========== RESULTAT ==========")

    # Vérification du seuil de confiance
    if confidence >= CONFIDENCE_THRESHOLD:

        print("Valeur du billet :", predicted_class, "FCFA")
        print(f"Confiance : {confidence:.2f}%")

    else:

        print("Reprends la photo.")
        print(f"Confiance insuffisante : {confidence:.2f}%")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Utilisation :")
        print("python3 src/predict.py chemin/vers/image.jpg")
        sys.exit(1)

    predict_banknote(sys.argv[1])