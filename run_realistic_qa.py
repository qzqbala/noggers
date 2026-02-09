from pathlib import Path
import json
import sys

# ensure repo root on sys.path
ROOT = Path(__file__).resolve().parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.inference.predictor import Predictor
from sensors.analysis.rules import evaluate_risk
from common.fusion import fuse_context
from nlp_llm.get_client import get_client
from nlp_llm.engine import LLMQAEngine
from nlp_llm.adapter import map_llm_output_to_actions
from nlp_llm.mock_client import MockClient
import os
import argparse

# Example inputs
IMAGE_PATH = Path('vision/data/raw/example.jpg')
SENSOR_READING = {
    'soil_moisture': 18.5,
    'humidity': 45.2,
    'air_temperature': 30.0,
    'light_lux': 8000,
}
QUESTION = "Given image and sensor data, is the plant at risk and what should I do?"


def build_prompt_preview(engine: LLMQAEngine, context: dict, question: str) -> str:
    """Recreate the full prompt that would be sent to the LLM (preview only)."""
    context_json = json.dumps(context, indent=2)
    try:
        context_section = engine.context_prompt.format(context=context_json, question=question)
    except Exception:
        context_section = engine.context_prompt.format(context=context_json)

    full_prompt = f"""
{engine.system_prompt}

{engine.policy_prompt}

{engine.reasoning_prompt}

{context_section}

USER QUESTION:
{question}

{engine.output_prompt}
"""
    # note: engine will append JSON enforcement if real API key present
    return full_prompt


def run():
    parser = argparse.ArgumentParser(description='Run a realistic QA pipeline (mock by default).')
    parser.add_argument('--live', action='store_true', help='Allow a live LLM call if `LLM_API_KEY` is set in the environment')
    args = parser.parse_args()
    predictor = Predictor()
    print('Running vision inference...')
    vision_out = predictor.predict_single(IMAGE_PATH)
    print('Vision output:')
    print(json.dumps(vision_out, indent=2))

    print('\nEvaluating sensors...')
    sensor_risk = evaluate_risk(SENSOR_READING)
    print(json.dumps(sensor_risk, indent=2))

    # Create PlantContext-like dict for LLM
    plant_context = {
        'vision': vision_out,
        'sensors': sensor_risk,
        'explanation': 'Automated fusion for local QA run',
        'agreement': None,
    }

    # Build engine: ask get_client() to pick the right client (it will try env and .env files)
    client = get_client()
    # If user explicitly requested live but we still have a MockClient, abort
    if args.live and isinstance(client, MockClient):
        print('ERROR: --live requested but no real LLM client is available (no API key found). Aborting live call.')
        return

    if isinstance(client, MockClient):
        print('Using Mock LLM client (offline). To run real LLM, provide credentials in env or .env and re-run with --live.')
    else:
        print('Using a real LLM client.')

    engine = LLMQAEngine(client)

    # Show the prompt preview
    prompt_preview = build_prompt_preview(engine, plant_context, QUESTION)
    print('\n--- PROMPT PREVIEW (sent to LLM) ---')
    print(prompt_preview[:4000])

    # Call the engine and print validated output
    print('\nCalling LLM engine...')
    try:
        out = engine.answer(plant_context, QUESTION)
    except Exception as e:
        print('\nLLM call failed:')
        print(e)
        return

    print('\n--- LLM OUTPUT ---')
    print(out)

    # If engine returned JSON string, pretty-print it
    try:
        parsed = json.loads(out)
        print('\n--- PARSED JSON ---')
        print(json.dumps(parsed, indent=2))
        # Map validated LLM output into actionable plan
        try:
            actions = map_llm_output_to_actions(parsed)
            print('\n--- ACTION PLAN ---')
            print(json.dumps(actions, indent=2))
        except Exception:
            print('\n--- ACTION PLAN ---\nFailed to map LLM output to actions')
    except Exception:
        pass


if __name__ == '__main__':
    run()
