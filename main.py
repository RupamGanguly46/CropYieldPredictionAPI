import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Load your model
model = pickle.load(open("crop_yield_model.pkl", "rb"))

# FastAPI app
app = FastAPI(title="Public Crop Yield Prediction API")

# Input structure
class InputData(BaseModel):
    inputs: list   # list of values in correct order

@app.post("/predict")
def predict(data: InputData):
    columns = [
        "Region",
        "Soil_Type",
        "Crop",
        "Rainfall_mm",
        "Temperature_Celsius",
        "Fertilizer_Used",
        "Irrigation_Used",
        "Weather_Condition",
        "Days_to_Harvest"
    ]

    df = pd.DataFrame([data.inputs], columns=columns)
    
    prediction = model.predict(df)[0]
    
    return {"prediction": float(prediction)}
