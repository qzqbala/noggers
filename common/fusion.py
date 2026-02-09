from __future__ import annotations

from datetime import datetime
from typing import Optional

from common.schemas import VisionOutput, PlantState, PlantContext


def _semantic_match(vision_label: str, sensor_risk: str) -> float:
    """Return a score [0,1] indicating semantic agreement between labels.

    Uses a simple substring and keyword mapping approach to avoid heavy NLP.
    """
    if not vision_label or not sensor_risk:
        return 0.0

    v = vision_label.lower()
    s = sensor_risk.lower()

    # direct substring match
    if s in v or v in s:
        return 1.0

    # heuristic keyword mapping
    mapping = {
        "fungal": ["mildew", "rust", "spot", "fungus", "blight"],
        "drought": ["dry", "wilt", "brown", "drought"],
        "heat": ["scorch", "sunburn", "heat"],
        "cold": ["freeze", "frost", "cold"],
    }

    for key, keywords in mapping.items():
        if key in s and any(k in v for k in keywords):
            return 0.9

    # low default similarity
    return 0.0


def fuse_context(
    vision: Optional[VisionOutput],
    sensors: Optional[PlantState],
) -> PlantContext:
    """Combine vision and sensor signals into a unified `PlantContext`.

    Adds `agreement` (bool), `agreement_score` (float), and provenance metadata
    for both vision and sensors to the returned `PlantContext`.
    """

    parts = []
    agreement: Optional[bool] = None
    agreement_score = 0.0

    # provenance
    provenance = {"vision": None, "sensors": None, "fused_at": datetime.utcnow().isoformat() + "Z"}

    if vision is not None:
        provenance["vision"] = {"detections_count": len(vision.detections), "model_uncertainty": vision.model_uncertainty}

    if sensors is not None:
        provenance["sensors"] = {"risk_type": sensors.risk_type, "stress_level": sensors.stress_level}

    if vision and sensors:
        if vision.detections:
            top = vision.detections[0].disease
            agreement_score = _semantic_match(top, sensors.risk_type)
            agreement = agreement_score >= 0.75
            if agreement:
                parts.append("Visual and sensor signals are in agreement on likely risk.")
            else:
                parts.append("Visual and sensor signals show limited agreement; results differ.")
        else:
            parts.append("No visual detections; relying on sensor-derived assessment.")

        parts.append(f"Sensor risk: {sensors.risk_type} (stress={sensors.stress_level:.2f}).")

    elif vision:
        parts.append("Only visual information available; sensor data missing.")

    elif sensors:
        parts.append("Only sensor data available; visual confirmation absent.")

    else:
        parts.append("No data available.")

    context = PlantContext(vision=vision, sensors=sensors)
    context.explanation = " ".join(parts)
    context.agreement = agreement
    # attach numeric score for downstream logic
    setattr(context, "agreement_score", float(agreement_score))
    setattr(context, "provenance", provenance)

    return context
