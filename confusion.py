import numpy as np, tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

val = tf.keras.utils.image_dataset_from_directory(
    "data/val", image_size=(128, 128), batch_size=32,
    label_mode="binary", shuffle=False)
y_true = np.concatenate([y.numpy().ravel() for _, y in val]).astype(int)

for name in ["simple_cnn", "deeper_cnn", "optimized_cnn"]:
    model = tf.keras.models.load_model(f"models/{name}.keras")
    y_pred = (model.predict(val, verbose=0).ravel() > 0.5).astype(int)
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=2).numpy()
    acc = (y_true == y_pred).mean()
    print(name, "\n", cm, f"\naccuracy: {acc:.4f}\n")

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Cat", "Dog"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Cat", "Dog"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} (acc {acc:.2%})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(f"screenshots/confusion_{name}.png", dpi=150)