from pydantic import BaseModel, Field
from typing import Union

class CustomerData(BaseModel):
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., description="1 for yes, 0 for no")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., description="Number of months the customer has stayed")
    PhoneService: str = Field(..., description="Yes or No")
    MultipleLines: str = Field(..., description="Yes, No, or No phone service")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(..., description="Yes, No, or No internet service")
    OnlineBackup: str = Field(..., description="Yes, No, or No internet service")
    DeviceProtection: str = Field(..., description="Yes, No, or No internet service")
    TechSupport: str = Field(..., description="Yes, No, or No internet service")
    StreamingTV: str = Field(..., description="Yes, No, or No internet service")
    StreamingMovies: str = Field(..., description="Yes, No, or No internet service")
    Contract: str = Field(..., description="Month-to-month, One year, Two year")
    PaperlessBilling: str = Field(..., description="Yes or No")
    PaymentMethod: str = Field(..., description="Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)")
    MonthlyCharges: float = Field(..., description="The amount charged to the customer monthly")
    TotalCharges: Union[float, str] = Field(..., description="The total amount charged to the customer")

class PredictionResponse(BaseModel):
    churn_prediction: int = Field(..., description="1 if churn predicted, 0 otherwise")
    churn_probability: float = Field(..., description="Probability of churn")
