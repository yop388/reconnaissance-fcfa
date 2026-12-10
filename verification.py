
import tensorflow as tf
import numpy as np
import matplotlib
import sklearn
import PIL

print("TensorFlow :", tf.__version__)
print("NumPy :", np.__version__)
print("Matplotlib :", matplotlib.__version__)
print("Scikit-learn :", sklearn.__version__)
print("Pillow :", PIL.__version__)

print("\nGPU disponible :", tf.config.list_physical_devices("GPU"))

print("\nEnvironnement correctement initialise !")
