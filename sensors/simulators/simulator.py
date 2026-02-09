
import random
from datetime import datetime
from common.schemas import SensorReading


class SensorSimulator:
    def __init__(self, plant_type: str = "generic"):
        self.plant_type = plant_type

    def read(self) -> SensorReading:
        """
        Simulate one sensor reading.
        Values are chosen to resemble realistic plant conditions.
        """
        return SensorReading(
            timestamp=datetime.utcnow(),
            soil_moisture=random.uniform(20, 90),      # %
            air_temperature=random.uniform(10, 35),   # °C
            humidity=random.uniform(30, 90),           # %
            light_lux=random.uniform(300, 20000),      # lux
            ph=random.uniform(5.5, 7.5)
        )
