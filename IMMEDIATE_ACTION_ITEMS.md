# IMMEDIATE ACTION ITEMS

This file lists the concrete, short tasks to finish Phase 2 and reach a runnable end-to-end product.

1) Finalize postprocess.py (done by me)
   - Location: vision/inference/postprocess.py
   - What: class OutputPostprocessor present. No action needed unless you want different thresholds.

2) Integrate Predictor (done by me)
   - Location: vision/inference/predictor.py
   - What: `Predictor.predict_single(image)` runs inference using model, preprocessor, postprocessor, and quality assessor.
   - Quick test (from repo root):

```powershell
python -c "from vision.inference.predictor import Predictor; p=Predictor(); print(p.predict_single('vision/data/raw/example.jpg'))"
```

3) Validate dataset and rebuild class map (done by me)
   - Location: vision/training/dataset.py
   - What: Dataset now checks CSV columns and image file existence.

4) Sensors risk evaluator (done by me)
   - Location: sensors/analysis/rules.py
   - What: `evaluate_risk(reading)` returns a dict: timestamp, stress_level, risk_type, explanation.

5) LLM output validation (done by me)
   - Location: nlp_llm/engine.py
   - What: `LLMQAEngine.answer()` now prepends a warning if required headings are missing.

6) Run end-to-end smoke test (you)
   - Steps:
     - Ensure `vision/models/checkpoints/sanity.pt` exists
     - Ensure `vision/data/raw/` contains at least one test image `example.jpg`
     - Run the quick test below:

```powershell
python - <<'PY'
from vision.inference.predictor import Predictor
p = Predictor()
print(p.predict_single('vision/data/raw/example.jpg'))
PY
```

7) If you plan to deploy/serve:
   - Add a small CLI or FastAPI wrapper (task 8 in todo list)
   - Add unit tests for predictor and postprocessor

If you want, I can run the smoke test now (I will attempt to load the checkpoint and image). Reply "Run smoke test" to proceed.
