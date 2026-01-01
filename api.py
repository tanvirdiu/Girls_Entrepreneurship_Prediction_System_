from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load model bundle
bundle = joblib.load("gradient_boosting_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev phase
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([data.dict()])
    df = df.reindex(columns=features, fill_value=0)

    if scaler is not None:
        df = scaler.transform(df)

    prob = model.predict_proba(df)[0][1] * 100

    if prob >= 60:
        label = "High Entrepreneurial Potential"
    elif prob >= 50:
        label = "Moderate Entrepreneurial Potential"
    else:
        label = "Emerging Entrepreneurial Potential"

    return {
        "probability": round(prob, 2),
        "label": label
    }
