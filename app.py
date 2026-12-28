from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "classifier.joblib"


# Create the FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API for predicting customer churn using a Random Forest model.",
    version="1.0.0",
)


# Define the customer input structure
class Customer(BaseModel):
    CreditScore: int = Field(..., example=650)
    Gender: str = Field(..., example="Female")
    Age: int = Field(..., example=35)
    Tenure: int = Field(..., example=5)
    Balance: float = Field(..., example=50000.0)
    NumOfProducts: int = Field(..., example=2)
    HasCrCard: int = Field(..., example=1)
    IsActiveMember: int = Field(..., example=1)
    EstimatedSalary: float = Field(..., example=60000.0)


# Load the trained model from disk
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    raise RuntimeError(f"Could not load model: {e}")


# Prediction endpoint
@app.post("/predict")
def predict(customer: Customer):

    try:
        # Convert the input into a DataFrame
        customer_data = pd.DataFrame([customer.model_dump()])

        # Encode Gender exactly as during model training
        customer_data["Gender"] = customer_data["Gender"].map({
            "Female": 0,
            "Male": 1
        })

        if customer_data["Gender"].isnull().any():
            raise HTTPException(
                status_code=400,
                detail="Gender must be Female or Male."
            )

        # Make prediction
        prediction = model.predict(customer_data)

        # Return a readable result
        if int(prediction[0]) == 1:
            result = "Customer is likely to leave the bank."
        else:
            result = "Customer is likely to stay with the bank."

        return {
            "prediction": int(prediction[0]),
            "result": result
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
