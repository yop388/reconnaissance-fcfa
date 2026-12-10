
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

# Ordre identique à celui utilisé pendant l'entraînement
CLASS_NAMES = ["500", "1000", "2000", "5000", "10000"]

MODEL_PATH = "models/finetuning_best.keras"
IMG_SIZE = (224, 224)


def predict_banknote(image_path):

    if not Path(image_path).is_file():
        print("Erreur : image introuvable.")
        return

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE,
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = np.argmax(predictions)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = predictions[predicted_index] * 100

    print("\n========== RESULTAT ==========")
    print("Image :", image_path)
    print("Coupure prédite :", predicted_class, "FCFA")
    print(f"Score du modèle : {confidence:.2f}%")

    print("\nProbabilités de sortie par classe :")

    for i, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name} FCFA : {predictions[i] * 100:.2f}%")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Utilisation :")
        print("python3 src/predict.py chemin/vers/image.jpg")
        sys.exit(1)

    predict_banknote(sys.argv[1])