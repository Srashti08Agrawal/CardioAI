
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------
# 1. Load Heart Disease ML Model
# --------------------------------------------------

heart_bundle = joblib.load(
    MODELS_DIR / "cardioai_final_model.joblib"
)

heart_model = heart_bundle["model"]
heart_features = heart_bundle["feature_names"]


# --------------------------------------------------
# 2. Load ECG CNN Model
# --------------------------------------------------

ecg_model = load_model(
    MODELS_DIR / "ecg_cnn_baseline.keras"
)


# Load ECG class mapping
with open(
    MODELS_DIR / "ecg_class_mapping.json",
    "r",
    encoding="utf-8"
) as file:
    ecg_class_mapping = json.load(file)


# Load ECG preprocessing information
with open(
    MODELS_DIR / "ecg_preprocessing.json",
    "r",
    encoding="utf-8"
) as file:
    ecg_preprocessing = json.load(file)


ECG_MEAN = ecg_preprocessing["mean"]
ECG_STD = ecg_preprocessing["std"]
ECG_WINDOW_SIZE = ecg_preprocessing["window_samples"]


# --------------------------------------------------
# 3. Heart Disease Prediction
# --------------------------------------------------

def predict_heart_disease(features: dict):

    # Arrange input features in the exact training order
    input_data = pd.DataFrame(
        [[features[name] for name in heart_features]],
        columns=heart_features
    )

    prediction = int(heart_model.predict(input_data)[0])

    probability = heart_model.predict_proba(input_data)[0]

    return {
        "prediction": prediction,
        "result": (
            "Heart Disease Detected"
            if prediction == 1
            else "No Heart Disease Detected"
        ),
        "probability": float(probability[prediction])
    }


# --------------------------------------------------
# 4. ECG Arrhythmia Prediction
# --------------------------------------------------

def predict_ecg(ecg_samples: list):

    if len(ecg_samples) != ECG_WINDOW_SIZE:
        raise ValueError(
            f"Expected exactly {ECG_WINDOW_SIZE} ECG samples."
        )

    if ECG_STD == 0:
        raise ValueError("Invalid ECG standard deviation.")

    # Convert input to NumPy array
    ecg_array = np.array(ecg_samples, dtype=np.float32)

    if not np.all(np.isfinite(ecg_array)):
        raise ValueError("ECG samples must contain finite numbers.")

    # Apply training-set normalization
    ecg_scaled = (ecg_array - ECG_MEAN) / ECG_STD

    # CNN expects shape: (batch, samples, channels)
    ecg_input = ecg_scaled.reshape(1, ECG_WINDOW_SIZE, 1)

    # Predict heartbeat class
    probabilities = ecg_model.predict(ecg_input, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_class = ecg_class_mapping[str(predicted_index)]

    return {
        "predicted_class": predicted_class,
        "class_index": predicted_index,
        "confidence": float(probabilities[predicted_index])
    }
