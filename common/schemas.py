from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

# =========
# VISION
# =========
class DiseaseDetection(BaseModel):
    disease: str
    confidence: float


class VisionOutput(BaseModel):
    detections: List[DiseaseDetection]
    model_uncertainty: float
    image_quality: Optional[dict] = None


# =========
# SENSORS
# =========
class SensorReading(BaseModel):
    timestamp: datetime
    soil_moisture: float      # %
    air_temperature: float   # °C
    humidity: float           # %
    light_lux: float          # lux
    ph: Optional[float] = None


class PlantState(BaseModel):
    timestamp: datetime
    stress_level: float       # 0–1
    risk_type: str            # fungal | drought | heat | cold | ok
    explanation: str


# =========
# MULTIMODAL (задел)
# =========


class PlantContext(BaseModel):
    vision: Optional[VisionOutput] = None
    sensors: Optional[PlantState] = None

    # --- fusion metadata ---
    explanation: Optional[str] = None
    agreement: Optional[bool] = None
    agreement_score: Optional[float] = None
    provenance: Optional[dict] = None

