import cv2
import joblib
import numpy as np
import os

from pathlib import Path
from skimage.feature import hog

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "isl_svm_model.joblib"

# Check model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found! Run train_model.py first."
    )

# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
encoder = saved_data["encoder"]
hog_params = saved_data["hog_params"]

print("ISL AI Model Loaded Successfully!")

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Webcam not available!")

print("Real-Time ISL Prediction Started!")
print("Place one hand inside the green box.")
print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame not available!")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Define central square ROI
        box_size = min(300, height - 20, width - 20)

        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2

        x2 = x1 + box_size
        y2 = y1 + box_size

        # Draw ROI
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Extract hand image region
        roi = frame[y1:y2, x1:x2]

        # Convert to grayscale
        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        # Resize to training image size
        resized = cv2.resize(
            gray,
            (64, 64)
        )

        # Extract HOG features
        features = hog(
            resized,
            **hog_params
        )

        features = np.array(
            features
        ).reshape(1, -1)

        # Predict gesture
        prediction = model.predict(features)

        label = encoder.inverse_transform(
            prediction
        )[0]

        # Display prediction
        cv2.putText(
            frame,
            f"Prediction: {label}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Place gesture inside box",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Show webcam
        cv2.imshow(
            "ISL Real-Time Gesture Recognition",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Prediction system closed!")