import cv2
import os
import re
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from skimage.feature import hog

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "NoFilterModeDataSet"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "isl_svm_model.joblib"

# HOG feature extractor
hog_params = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # Convert to grayscale
    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # Resize image
    image = cv2.resize(image, (64, 64))

    # Extract HOG features
    features = hog(
        image,
        **hog_params
    )

    return features


# Check dataset folder
if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

X = []
y = []

# Read all images
for image_path in DATASET_DIR.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in [
        ".png", ".jpg", ".jpeg"
    ]:
        continue

    # Extract class name from filename
    match = re.match(
        r"^(.+?)(\d+)$",
        image_path.stem
    )

    if not match:
        continue

    label = match.group(1)

    features = extract_features(image_path)

    if features is not None:
        X.append(features)
        y.append(label)

    if len(X) % 500 == 0 and len(X) > 0:
        print("Images processed:", len(X))


if len(X) == 0:
    raise ValueError("No valid images found!")


X = np.array(X)
y = np.array(y)

print("\nDataset loaded successfully!")
print("Total images:", len(X))
print("Total classes:", len(set(y)))

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining model...")

# Train SVM classifier
model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=encoder.classes_
    )
)

# Save model and encoder
joblib.dump(
    {
        "model": model,
        "encoder": encoder,
        "hog_params": hog_params
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)