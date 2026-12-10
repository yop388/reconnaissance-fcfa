
from pathlib import Path
import shutil
import random
from PIL import Image

# Configuration
RAW_DIR = Path("dataset/version_2/raw")
OUTPUT_DIR = Path("dataset/version_2")

CLASSES = ["500", "1000", "2000", "5000", "10000"]

TRAIN_COUNT = 16
VAL_COUNT = 4
TEST_COUNT = 10

SEED = 42

random.seed(SEED)


def is_valid_image(image_path):
    """Vérifie qu'une image peut être ouverte."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def prepare_dataset():

    # Nettoyage des anciennes séparations
    for split in ["train", "val", "test"]:
        split_folder = OUTPUT_DIR / split

        if split_folder.exists():
            shutil.rmtree(split_folder)

        for denomination in CLASSES:
            folder = split_folder / denomination
            folder.mkdir(parents=True, exist_ok=True)

    for denomination in CLASSES:

        source_folder = RAW_DIR / denomination

        if not source_folder.exists():
            raise FileNotFoundError(
                f"Dossier introuvable : {source_folder}"
            )

        images = sorted(
            [
                p for p in source_folder.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
                and is_valid_image(p)
            ]
        )

        if len(images) != 30:
            raise ValueError(
                f"{denomination} FCFA : "
                f"{len(images)} images valides au lieu de 30."
            )

        # Mélange reproductible des images
        random.shuffle(images)

        train_images = images[:TRAIN_COUNT]
        val_images = images[TRAIN_COUNT:TRAIN_COUNT + VAL_COUNT]
        test_images = images[TRAIN_COUNT + VAL_COUNT:]

        splits = {
            "train": train_images,
            "val": val_images,
            "test": test_images
        }

        for split, selected_images in splits.items():

            destination = OUTPUT_DIR / split / denomination

            for image_path in selected_images:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

        print(
            f"{denomination} FCFA : "
            f"Train={len(train_images)}, "
            f"Val={len(val_images)}, "
            f"Test={len(test_images)}"
        )

    print("\nPréparation du dataset terminée !")


if __name__ == "__main__":
    prepare_dataset()