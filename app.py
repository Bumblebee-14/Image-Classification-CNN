import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==========================
# Page Configuration
# ==========================
st.set_page_config(
    page_title="Image Classification CNN",
    page_icon="🐶",
    layout="centered"
)

# ==========================
# Load Model
# ==========================
MODEL_PATH = "models/cnn_model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found!")
    st.info("Run train_model.py first.")
    st.stop()

model = load_model()

IMG_SIZE = (224, 224)

# ==========================
# Title
# ==========================
st.title("🐱🐶 Cats vs Dogs Classifier")
st.write("Upload an image and let the CNN classify it.")

# ==========================
# Upload Image
# ==========================
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = image.resize(IMG_SIZE)

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "🐶 Dog"
        confidence = prediction * 100
    else:
        label = "🐱 Cat"
        confidence = (1 - prediction) * 100

    st.success(f"Prediction: {label}")
    st.info(f"Confidence: {confidence:.2f}%")