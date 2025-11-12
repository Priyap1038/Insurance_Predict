from pydantic import BaseModel, Field
from typing import Dict

class PredictionResponse(BaseModel):
    predicted_category: str = Field(
        ..., 
        description="The predicted insurance premium category",
        examples=["High"]
    )
    confidence: float = Field(
        ...,
        description="The confidence score of the predicted class (range: 0 to 1)",
        examples= [0.85]
    )
    class_probabilities: Dict[str, float] = Field(
        ...,
        description="A dictionary mapping each class label to its predicted probability",
        examples=[{"Low":0.1, "Medium":0.05, "High":0.84}]
    )