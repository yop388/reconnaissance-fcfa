
import pandas as pd
import matplotlib.pyplot as plt

history = pd.read_csv("results/training_history.csv")

# Courbe de l'accuracy
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["accuracy"], label="Entraînement")
plt.plot(history["epoch"], history["val_accuracy"], label="Validation")
plt.title("Évolution de l'accuracy")
plt.xlabel("Époque")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/accuracy_curve.png", dpi=150)
plt.show()

# Courbe de la loss
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["loss"], label="Entraînement")
plt.plot(history["epoch"], history["val_loss"], label="Validation")
plt.title("Évolution de la loss")
plt.xlabel("Époque")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/loss_curve.png", dpi=150)
plt.show()

print("Graphiques sauvegardés dans results/")
