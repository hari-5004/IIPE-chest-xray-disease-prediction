import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input


CLASS_NAMES = [
    "Cardiomegaly",
    "Emphysema",
    "Effusion",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Atelectasis",
    "Pneumothorax",
    "Pleural_Thickening",
    "Pneumonia",
    "Fibrosis",
    "Edema",
    "Consolidation",
]

BASE_DIR = os.path.dirname(__file__)

MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "densenet121_weights.h5"),
    os.path.join(BASE_DIR, "models", "Dense_net_b1_trained_weights.h5"),
]

IMG_SIZE = (224, 224)


@st.cache_resource
def load_model() -> Tuple[tf.keras.Model, str]:
    """Load a full model first; if that fails, build DenseNet121 and load weights."""

    model_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
    if model_path is None:
        raise FileNotFoundError(
            "No model file found in models/. Expected one of: " + ", ".join(MODEL_CANDIDATES)
        )

    # Try loading as a full serialized model first.
    try:
        full_model = tf.keras.models.load_model(model_path, compile=False)
        return full_model, model_path
    except Exception as full_model_error:
        pass

    # Fallback: build architecture and load weight-only file.
    # The provided .h5 stores top-level layers as:
    # densenet121 -> global_average_pooling2d_2 -> dense_2
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_1")
    base = tf.keras.applications.DenseNet121(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        name="densenet121",
    )
    x = base(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d_2")(x)
    output = tf.keras.layers.Dense(len(CLASS_NAMES), activation="sigmoid", name="dense_2")(x)
    model = tf.keras.Model(inputs=inputs, outputs=output)

    try:
        model.load_weights(model_path)
        return model, model_path
    except Exception as weights_error:
        raise RuntimeError(
            f"Unable to load model from '{model_path}'. "
            f"Full-model load error: {full_model_error}. "
            f"Weight-only load error: {weights_error}."
        ) from weights_error


def preprocess_image(uploaded_image: Image.Image) -> np.ndarray:
    """Convert uploaded image to model-ready tensor."""

    img = uploaded_image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def main() -> None:
    st.set_page_config(page_title="Chest X-ray Multi-label Prediction", layout="centered")

    st.title("Chest X-ray Disease Prediction (DenseNet121)")
    st.write("Upload a chest X-ray image to get multi-label predictions for 14 classes.")

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Prediction threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)

    try:
        model, used_model_path = load_model()
        st.success(f"Model loaded from: `{used_model_path}`")
    except Exception as e:
        st.error("Failed to load model. Check architecture/weights compatibility.")
        st.exception(e)
        st.stop()

    uploaded_file = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.info("Please upload an image file to run prediction.")
        return

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Chest X-ray", use_container_width=True)

    if st.button("Predict", type="primary"):
        input_tensor = preprocess_image(image)
        probs = model.predict(input_tensor, verbose=0)[0]

        results_df = pd.DataFrame({"Class": CLASS_NAMES, "Probability": probs})
        results_df = results_df.sort_values("Probability", ascending=False).reset_index(drop=True)

        st.subheader("Predictions")
        st.dataframe(
            results_df.style.format({"Probability": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        predicted = results_df[results_df["Probability"] >= threshold]

        st.subheader(f"Classes above threshold ({threshold:.2f})")
        if predicted.empty:
            st.write("No class is above the selected threshold.")
        else:
            st.write(", ".join(
                [f"{row.Class} ({row.Probability:.3f})" for row in predicted.itertuples(index=False)]
            ))


if __name__ == "__main__":
    main()

