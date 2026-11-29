import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "models/model.joblib"
app = FastAPI(title="MP051 Fuel Station Sales API")
model = joblib.load(MODEL_PATH)


class FuelFeatures(BaseModel):
    highway_distance_km: float
    nearby_pumps: int
    price_rs: float
    trucks_passing: int
    temp_c: float
    staff: int
    ownership: str
    zone: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: FuelFeatures):
    df = pd.DataFrame([payload.model_dump()])
    pred = float(model.predict(df)[0])
    return {"predicted_litres_per_day": round(pred, 2)}