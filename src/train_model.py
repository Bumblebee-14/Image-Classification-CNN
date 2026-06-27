import os
import pathlib
import tensorflow as tf
import matplotlib.pyplot as plt

# ======================================
# Configuration
# ======================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ======================================
# Download Dataset Automatically
# ======================================
print("Downloading dataset...")

dataset_url = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"

data_dir = tf.keras.utils.get_file(
    "cats_and_dogs_filtered",
    origin=dataset_url,
    extract=True
)

data_dir = pathlib.Path(data_dir).parent / "cats_and_dogs_filtered"

train_dir = data_dir / "train"
validation_dir = data_dir / "validation"

print("Dataset Ready!")

# ======================================
# Load Dataset
# ======================================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    validation_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# ======================================
# CNN Model
# ======================================
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

# ======================================
# Compile Model
# ======================================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ======================================
# Train Model
# ======================================
print("\nTraining Model...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ======================================
# Save Model
# ======================================
os.makedirs("models", exist_ok=True)

model.save("models/cnn_model.keras")

print("\nModel Saved Successfully!")

# ======================================
# Save Accuracy/Loss Graphs
# ======================================
os.makedirs("outputs/graphs", exist_ok=True)

# Accuracy
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("outputs/graphs/accuracy.png")
plt.close()

# Loss
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("outputs/graphs/loss.png")
plt.close()

print("\nGraphs Saved!")

print("\nTraining Completed Successfully!")