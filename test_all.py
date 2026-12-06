import os, numpy as np, tensorflow as tf
from PIL import Image

EXPECTED = {
    "test_sample_01.jpg": "Cat",
    "test_sample_02.jpg": "Dog",
    "test_sample_03.jpg": "Cat",
    "test_sample_04.jpg": "Dog",
    "test_sample_05.jpg": "Cat",
    "test_sample_06.jpg": "Dog",
    "test_sample_07.jpg": "Cat",
    "test_sample_08.jpg": "Dog",
    "test_sample_09.jpg": "Cat",
    "test_sample_10.jpg": "Dog",
}
NAMES = ["simple_cnn", "deeper_cnn", "optimized_cnn"]
models = {n: tf.keras.models.load_model(f"models/{n}.keras") for n in NAMES}

print("| Image | Expected | Model | Predicted | Confidence (%) | Result |")
print("|---|---|---|---|---|---|")
for f, exp in EXPECTED.items():
    img = np.array(Image.open(f"test_images/{f}").convert("RGB"))
    x = tf.image.resize(img, (128, 128))[None, ...]
    for n in NAMES:
        p = float(models[n].predict(x, verbose=0)[0][0])
        label = "Dog" if p > 0.5 else "Cat"
        conf = (p if p > 0.5 else 1 - p) * 100
        print(f"| {f} | {exp} | {n}.keras | {label} | {conf:.2f} | "
              f"{'Pass' if label == exp else 'Fail'} |")