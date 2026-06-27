import tensorflow as tf
import numpy as np
from PIL import Image
import sys
import os

# ==========================
# Load Trained Model
# ==========================
MODEL_PATH = "models/cnn_model.keras"

if not os.path.exists(MODEL_PATH):
    print("❌ Model not found!")
    print("Run train_model.py first.")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)

# ==========================
# Image Settings
# ==========================
IMG_SIZE = (224, 224)

# ==========================
# Prediction Function
# ==========================
def predict_image(image_path):

    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "🐶 Dog"
        confidence = prediction * 100
    else:
        label = "🐱 Cat"
        confidence = (1 - prediction) * 100

    print("\nPrediction")
    print("----------------------")
    print(f"Class      : {label}")
    print(f"Confidence : {confidence:.2f}%")

# ==========================
# Main
# ==========================
if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage:")
        print("python src/predict.py image.jpg")
    else:
        predict_image(sys.argv[1])