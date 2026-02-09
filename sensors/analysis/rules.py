from datetime import datetime


def evaluate_risk(reading) -> dict:
    """Evaluate environmental readings and return a PlantState-like dict.

    The function accepts an object with attributes or a dict with keys:
    soil_moisture, humidity, air_temperature, light_lux, ph (optional).

    Returns a dict with keys: timestamp, stress_level, risk_type, explanation
    """
    # Support both attribute access and dict-like reading
    def _get(key, default=None):
        if isinstance(reading, dict):
            return reading.get(key, default)
        return getattr(reading, key, default)

    soil = _get("soil_moisture", 0)
    hum = _get("humidity", 0)
    temp = _get("air_temperature", 0)
    light = _get("light_lux", 0)

    reasons = []

    if soil is None:
        soil = 0
    if hum is None:
        hum = 0
    if temp is None:
        temp = 0

    # Heuristic rules (weighted)
    if soil > 75 and hum > 70:
        reasons.append("High soil moisture combined with high humidity increases fungal risk")
    if soil < 30:
        reasons.append("Low soil moisture indicates potential drought stress")
    if temp > 32:
        reasons.append("High air temperature may cause heat stress")
    if temp < 12:
        reasons.append("Low air temperature may cause cold stress")
    if light < 100:
        reasons.append("Low light levels may reduce plant vigor")

    if not reasons:
        stress_level = 0.05
        risk_type = "ok"
        explanation = "Environmental conditions are within normal range"
    else:
        # compute stress level as clipped function of number and severity
        base = 0.15 * len(reasons)
        # add humidity penalty for fungal
        if any("fungal" in r.lower() for r in reasons):
            base += 0.1
        stress_level = min(1.0, base)

        # choose primary risk type by keyword
        first = reasons[0].lower()
        if "fungal" in first:
            risk_type = "fungal"
        elif "drought" in first or "low soil" in first:
            risk_type = "drought"
        elif "heat" in first:
            risk_type = "heat"
        elif "cold" in first:
            risk_type = "cold"
        else:
            risk_type = "environmental"

        explanation = "; ".join(reasons)

    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "stress_level": float(stress_level),
        "risk_type": risk_type,
        "explanation": explanation,
    }


__all__ = ["evaluate_risk"]
