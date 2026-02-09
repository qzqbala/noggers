from pathlib import Path
import json
from datetime import datetime

# Ensure repo root importable
import sys
ROOT = Path(__file__).resolve().parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.inference.predictor import Predictor
from sensors.analysis.rules import evaluate_risk
from common.fusion import fuse_context
from nlp_llm.engine import LLMQAEngine
from nlp_llm.mock_client import MockClient

# Use existing synthetic example image and a sample sensor reading
IMAGE_PATH = Path('vision/data/raw/example.jpg')
SENSOR_READING = {
    'soil_moisture': 20,
    'humidity': 40,
    'air_temperature': 28,
    'light_lux': 10000,
}
QUESTION = 'Is my plant at risk and what should I do?'


def run():
    p = Predictor()
    v_out = p.predict_single(IMAGE_PATH)

    # sensors -> risk
    risk = evaluate_risk(SENSOR_READING)

    # fuse
    context = fuse_context(
        None if not v_out else None,  # we keep predictor output separate below
        None
    )

    # Build minimal multimodal context for LLM
    plant_context = {
        'vision': v_out,
        'sensors': risk,
        'explanation': 'Local fusion test',
        'agreement': None,
    }

    engine = LLMQAEngine(client=MockClient())
    ans = engine.answer(plant_context, QUESTION)

    print('--- PLANT CONTEXT ---')
    print(json.dumps(plant_context, indent=2))
    print('\n--- LLM ANSWER ---')
    print(ans)


if __name__ == '__main__':
    run()
