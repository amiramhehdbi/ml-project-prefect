import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    _feature_engineering,
    predict as model_predict,
    NUM_COLS,
    CAT_COLS,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "preprocessor.joblib")

# Chargement du preprocessor
preprocessor = joblib.load(PREPROCESSOR_PATH)

app = FastAPI(
    title="Adult Income Prediction API",
    description="API REST pour prédire le revenu d'une personne.",
    version="1.0.0",
)


# Schéma Pydantic : données reçues par l'API
class PredictionInput(BaseModel):
    age: int = Field(ge=1, le=100, examples=[39])
    workclass: str = Field(examples=["Private"])
    education_num: int = Field(ge=1, le=16, examples=[13])
    marital_status: str = Field(examples=["Married-civ-spouse"])
    occupation: str = Field(examples=["Exec-managerial"])
    relationship: str = Field(examples=["Husband"])
    race: str = Field(examples=["White"])
    sex: str = Field(examples=["Male"])
    capital_gain: float = Field(ge=0, examples=[2174])
    capital_loss: float = Field(ge=0, examples=[0])
    hours_per_week: float = Field(ge=1, le=168, examples=[40])


@app.get("/")
def home():
    return {"message": "Adult Income Prediction API is running"}


@app.post("/predict")
def predict_income(data: PredictionInput):

    try:
        # Conversion des données reçues en DataFrame
        df = pd.DataFrame([data.model_dump()])

        # Feature Engineering
        df = _feature_engineering(df)

        # Sélection et transformation des features
        features = preprocessor.transform(df[NUM_COLS + CAT_COLS])

        # Prédiction avec la fonction du projet
        prediction = model_predict(features, model_path=MODEL_PATH)

        result = int(prediction[0])

        return {
            "prediction": result,
            "income": ">50K" if result == 1 else "<=50K",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


