import tensorflow as tf
from tensorflow.keras import layers, models

IMG = (128, 128)
EPOCHS = 15

train = tf.keras.utils.image_dataset_from_directory(
    "data/train", image_size=IMG, batch_size=32, label_mode="binary")
val = tf.keras.utils.image_dataset_from_directory(
    "data/val", image_size=IMG, batch_size=32, label_mode="binary")

print("Class names:", train.class_names)  # ['cats', 'dogs'] -> cat = 0, dog = 1


def simple_cnn():
    return models.Sequential([
        layers.Input((*IMG, 3)),
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(1, activation="sigmoid")])


def deeper_cnn():
    return models.Sequential([
        layers.Input((*IMG, 3)),
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid")])


def optimized_cnn():
    aug = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1)])
    return models.Sequential([
        layers.Input((*IMG, 3)),
        aug,
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid")])


results = []
for name, build in [("simple_cnn", simple_cnn),
                    ("deeper_cnn", deeper_cnn),
                    ("optimized_cnn", optimized_cnn)]:
    print(f"\n===== Training {name} =====")
    m = build()
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    h = m.fit(train, validation_data=val, epochs=EPOCHS)
    line = (f"{name} | train_acc: {h.history['accuracy'][-1]:.4f} "
            f"| val_acc: {h.history['val_accuracy'][-1]:.4f} "
            f"| train_loss: {h.history['loss'][-1]:.4f} "
            f"| val_loss: {h.history['val_loss'][-1]:.4f}")
    print(line)
    results.append(line)
    m.save(f"models/{name}.keras")

with open("results.txt", "w") as f:
    f.write("\n".join(results))
print("\nSaved results to results.txt")