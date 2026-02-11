import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATASET_PATH = "dataset"

images = []
labels = []

# Load images
for label in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = img / 255.0
        images.append(img)
        labels.append(int(label))

images = np.array(images)
labels = np.array(labels)

# Reshape
images = images.reshape(-1, 28, 28, 1)

# Shuffle dataset
indices = np.arange(len(images))
np.random.shuffle(indices)

images = images[indices]
labels = labels[indices]

# Split into train/test
split = int(0.8 * len(images))
x_train, x_test = images[:split], images[split:]
y_train, y_test = labels[:split], labels[split:]

# Build model
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train, y_train, epochs=15, validation_data=(x_test, y_test))

model.save("custom_model.h5")

print("Custom model trained and saved!")
