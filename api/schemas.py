
from pydantic import BaseModel


# Heart Disease Prediction Input
class HeartDiseaseRequest(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


# ECG Arrhythmia Prediction Input
class ECGRequest(BaseModel):
    ecg_samples: list[float]
