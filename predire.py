
import sys
from src.predict import predict_banknote


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Utilisation :")
        print("python3 predire.py chemin/vers/image.jpg")
        sys.exit(1)

    predict_banknote(sys.argv[1])
