from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

API_KEY = "your-secret-key-here"

class PatientData(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(data: PatientData, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    if len(data.features) != 30:
        raise HTTPException(status_code=400, detail="Expected 30 features")

    X = np.array(data.features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    return {
        "prediction": "benign" if prediction == 1 else "malignant",
        "probability_benign": float(probability)
    }

@app.get("/")
def root():
    return {"status": "API is running"}
