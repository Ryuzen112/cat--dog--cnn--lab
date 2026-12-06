import tensorflow as tf, os

url = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
path = tf.keras.utils.get_file("cats_and_dogs.zip", origin=url, extract=True)
base = os.path.join(os.path.dirname(path), "cats_and_dogs_filtered")
print("Dataset is at:", base)