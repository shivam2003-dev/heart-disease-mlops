from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PatientRecord(BaseModel):
    """One patient – UCI Cleveland encoding."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 63,
                "sex": 1,
                "cp": 1,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 3,
                "ca": 0,
                "thal": 6,
            }
        }
    )

    age: float = Field(..., ge=18, le=100, description="years")
    sex: int = Field(..., ge=0, le=1, description="1=male, 0=female")
    cp: int = Field(..., ge=1, le=4, description="chest pain type 1-4")
    trestbps: float = Field(..., ge=60, le=250, description="resting BP mm Hg")
    chol: float = Field(..., ge=80, le=700, description="serum cholesterol mg/dl")
    fbs: int = Field(..., ge=0, le=1, description="fasting blood sugar >120 mg/dl")
    restecg: int = Field(..., ge=0, le=2)
    thalach: float = Field(..., ge=50, le=230, description="max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="exercise induced angina")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression")
    slope: int = Field(..., ge=1, le=3)
    ca: float | None = Field(None, ge=0, le=3, description="major vessels (nullable)")
    thal: float | None = Field(None, description="3=normal,6=fixed,7=reversible (nullable)")


class BatchRequest(BaseModel):
    records: list[PatientRecord] = Field(..., min_length=1, max_length=500)


class Prediction(BaseModel):
    prediction: int
    label: str
    probability_disease: float
    confidence: float
    risk_band: str


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]
