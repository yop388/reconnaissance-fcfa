import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV3Small


# Configuration
IMG_SIZE = (224, 224)
NUM_CLASSES = 5

# Modèle principal
def build_model():

    # 1. Entrée du réseau
    inputs = layers.Input(
        shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        name="image_input"
    )

    # 2. Chargement de MobileNetV3-Small
    base_model = MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True
    )

    # 3. Gel des couches préentraînées
    base_model.trainable = False

    # 4. Extraction des caractéristiques
    x = base_model(inputs, training=False)

    # 5. Réduction des caractéristiques
    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    # 6. Régularisation
    x = layers.Dropout(0.3, name="dropout")(x)

    # 7. Couche de classification
    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification"
    )(x)

    # 8. Construction du modèle final
    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="FCFA_MobileNetV3Small"
    )

    return model


if __name__ == "__main__":

    model = build_model()

    # Compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\n========== ARCHITECTURE DU MODELE ==========\n")

    model.summary()

    print("\nNombre total de paramètres :",
          model.count_params())

    print("\nNombre de paramètres entraînables :",
          sum(
              tf.size(variable).numpy()
              for variable in model.trainable_variables
          )
    )

    print("\nModèle construit et compilé avec succès !")
