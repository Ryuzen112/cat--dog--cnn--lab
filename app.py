import gradio as gr
import tensorflow as tf

NAMES = ["simple_cnn", "deeper_cnn", "optimized_cnn"]
MODELS = {n: tf.keras.models.load_model(f"models/{n}.keras") for n in NAMES}


def predict(img, model_name):
    if img is None:
        return "Please upload an image."
    x = tf.image.resize(img, (128, 128))[None, ...]
    p = float(MODELS[model_name].predict(x, verbose=0)[0][0])
    label = "Dog" if p > 0.5 else "Cat"
    conf = p if p > 0.5 else 1 - p
    return f"{label} ({conf * 100:.2f}%)"


gr.Interface(
    predict,
    [gr.Image(type="numpy"), gr.Dropdown(NAMES, value="optimized_cnn")],
    "text",
    title="Cat vs Dog Classifier",
).launch()