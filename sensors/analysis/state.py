from datetime import datetime
from common.schemas import PlantState
from sensors.analysis.rules import evaluate_risk


def build_plant_state(sensor_reading):
    stress, risk_type, explanation = evaluate_risk(sensor_reading)

    return PlantState(
        timestamp=datetime.utcnow(),
        stress_level=stress,
        risk_type=risk_type,
        explanation=explanation
    )
