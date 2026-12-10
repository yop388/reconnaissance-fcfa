
from pathlib import Path
from PIL import Image

DATASET_DIR = Path("../dataset/raw")

CLASSES = ["500", "1000", "2000", "5000", "10000"]

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}


def check_dataset():

    total_images = 0

    print("\nVERIFICATION DU DATASET FCFA\n")

    for class_name in CLASSES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            print(f"[ERREUR] Dossier absent : {class_name}")
            continue

        images = [
            file for file in class_dir.iterdir()
            if file.suffix.lower() in SUPPORTED_FORMATS
        ]

        valid_images = 0
        invalid_images = 0

        for image_path in images:

            try:
                with Image.open(image_path) as img:
                    img.verify()

                valid_images += 1

            except Exception:
                invalid_images += 1
                print(f"[IMAGE INVALIDE] {image_path}")

        total_images += valid_images

        print(
            f"{class_name} FCFA : "
            f"{valid_images} images valides, "
            f"{invalid_images} invalides"
        )

    print("\nTOTAL :", total_images, "images valides")

    if total_images == 150:
        print("Objectif initial atteint !")
    else:
        print("Dataset incomplet ou contenant des images invalides.")


if __name__ == "__main__":
    check_dataset()
