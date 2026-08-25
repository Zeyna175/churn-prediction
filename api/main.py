from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Churn Prediction API", version="1.0.0")

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'pipeline_final.joblib')
SEUIL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'seuil_optimal.joblib')

pipeline = joblib.load(MODEL_PATH)
seuil_optimal = joblib.load(SEUIL_PATH)

EXPECTED_FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges', 'tenure_group'
]

class ClientData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    tenure_group: str

@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}

@app.post("/predict")
def predict(client: ClientData):
    try:
        data = pd.DataFrame([client.dict()])
        proba = pipeline.predict_proba(data)[:, 1][0]
        prediction = int(proba >= seuil_optimal)
        return {
            "prediction": "Churn" if prediction == 1 else "No Churn",
            "probabilite_churn": round(float(proba), 4),
            "seuil_utilise": seuil_optimal
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "features_attendues": EXPECTED_FEATURES,
        "modele": "Régression Logistique (tunée avec Optuna)",
        "seuil_decision": seuil_optimal,
        "metrique_principale": "F2-score",
        "performance_validation": "F2-score = 0.7201 (validation croisée, tuning Optuna)"
    }