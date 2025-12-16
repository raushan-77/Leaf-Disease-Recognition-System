import tensorflow as tf
import numpy as np
import cv2
import os

# Load trained model
model = tf.keras.models.load_model("leaf_disease_model.h5")

# Get class names from training folder
class_names = os.listdir("dataset/Train")

# Read and preprocess image
img_path = "test_leaf.jpg"
img = cv2.imread(img_path)

if img is None:
    raise ValueError("Image not found. Check test_leaf.jpg location and name.")

img = cv2.resize(img, (224, 224))
img = img / 255.0
img = np.reshape(img, (1, 224, 224, 3))

# Predict
prediction = model.predict(img)
predicted_class = class_names[np.argmax(prediction)]

print("Predicted Disease:", predicted_class)
