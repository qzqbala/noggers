from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from vision.inference.predictor import Predictor
from common.fusion import fuse_context
from sensors.analysis.rules import evaluate_risk
from common.schemas import VisionOutput, DiseaseDetection, PlantState
from nlp_llm.engine import LLMQAEngine
from nlp_llm.get_client import get_client
from nlp_llm.adapter import map_llm_output_to_actions

app = FastAPI(title="Vision Inference API")

# single Predictor and LLM engine instances for the server
_predictor: Optional[Predictor] = None
_engine: Optional[LLMQAEngine] = None


def get_predictor(checkpoint: Optional[str] = None, classes_dir: Optional[str] = None) -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(checkpoint_path=checkpoint, class_names=None if not classes_dir else sorted([d.name for d in Path(classes_dir).iterdir() if d.is_dir()]))
    return _predictor


def get_engine() -> LLMQAEngine:
    global _engine
    if _engine is None:
        _engine = LLMQAEngine(client=get_client())
    return _engine


@app.post("/predict")
async def predict_image(file: UploadFile = File(...), checkpoint: Optional[str] = None, classes_dir: Optional[str] = None):
    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {e}")

    predictor = get_predictor(checkpoint=checkpoint, classes_dir=classes_dir)
    result = predictor.predict_single(img)
    return JSONResponse(content=result)


@app.post("/qa")
async def qa_endpoint(
    question: str,
    file: UploadFile | None = None,
    sensors_json: str | None = None,
    checkpoint: Optional[str] = None,
    classes_dir: Optional[str] = None,
):
    # Gather vision output if image provided
    vision_out = None
    predictor = get_predictor(checkpoint=checkpoint, classes_dir=classes_dir)
    if file is not None:
        try:
            content = await file.read()
            img = Image.open(io.BytesIO(content)).convert("RGB")
            v = predictor.predict_single(img)
            detections = [DiseaseDetection(disease=d["disease"], confidence=d["confidence"]) for d in v.get("detections", [])]
            vision_out = VisionOutput(
                detections=detections,
                model_uncertainty=v.get("model_uncertainty", 1.0),
                image_quality=v.get("image_quality") if isinstance(v.get("image_quality"), dict) else {"level": v.get("image_quality", "unknown")},
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process image: {e}")

    # Gather sensors-based PlantState
    sensors_state = None
    if sensors_json:
        try:
            import json as _json
            from datetime import datetime as _dt

            raw = _json.loads(sensors_json)
            risk = evaluate_risk(raw)
            sensors_state = PlantState(timestamp=_dt.utcnow(), stress_level=risk["stress_level"], risk_type=risk["risk_type"], explanation=risk["explanation"])
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse sensors: {e}")

    # Fuse
    context = fuse_context(vision_out, sensors_state)

    # Call LLM QA engine
    engine = get_engine()
    ans = engine.answer(context.dict(), question)

    # Attempt to parse LLM JSON and map to actions
    action_plan = None
    try:
        import json as _json

        parsed = _json.loads(ans)
        action_plan = map_llm_output_to_actions(parsed)
    except Exception:
        action_plan = None

    return JSONResponse(content={"plant_context": context.dict(), "llm_answer": ans, "action_plan": action_plan})


@app.get("/health")
def health():
    return {"status": "ok"}
