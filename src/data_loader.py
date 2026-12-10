
import tensorflow as tf

# Configuration générale
DATA_DIR = "dataset/version_2"

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42

# Ordre explicite des cinq classes.
# Cet ordre sera aussi celui des sorties du modèle.
CLASS_NAMES = [
    "500",
    "1000",
    "2000",
    "5000",
    "10000"
]
from pathlib import Path

def count_images(directory):
    extensions = [".jpg", ".jpeg", ".png"]

    return sum(
        1 for file in Path(directory).rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    )


def load_datasets():

    # Chargement des images d'entraînement
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/train",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        color_mode="rgb",
        shuffle=True,
        seed=SEED
    )

    # Chargement des images de validation
    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/val",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        color_mode="rgb",
        shuffle=False
    )

    # Chargement des images de test
    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/test",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        color_mode="rgb",
        shuffle=False
    )

    # Optimisation du chargement des données
    train_ds = train_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    test_ds = test_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return train_ds, val_ds, test_ds, CLASS_NAMES


if __name__ == "__main__":

    train_ds, val_ds, test_ds, class_names = load_datasets()

    print("\n========== DATASET VERSION 2 ==========")

    print("Classes :", class_names)

    print("Images Train :", count_images(f"{DATA_DIR}/train"))
    print("Images Validation :", count_images(f"{DATA_DIR}/val"))
    print("Images Test :", count_images(f"{DATA_DIR}/test"))

    # Vérification d'un premier batch
    images, labels = next(iter(train_ds))

    print("\n========== PREMIER BATCH ==========")

    print("Forme des images :", images.shape)
    print("Forme des labels :", labels.shape)

    print("Type des images :", images.dtype)
    print("Type des labels :", labels.dtype)

    print("\nÉtiquettes du premier batch :")
    print(labels.numpy())

    print("\nChargement des données réussi !")
