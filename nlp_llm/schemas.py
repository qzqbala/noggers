from pydantic import BaseModel
from typing import List, Optional


class LLMRecommendedAction(BaseModel):
    action: str


class LLMOutput(BaseModel):
    plant_status: str
    data_summary: str
    explanation: str
    recommended_actions: List[str]
    confidence_level: str  # low | medium | high
    reason: Optional[str] = None


__all__ = ["LLMOutput", "LLMRecommendedAction"]
