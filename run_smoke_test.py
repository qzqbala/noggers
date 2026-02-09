from vision.inference.predictor import Predictor
import json, traceback

try:
    p = Predictor()
    out = p.predict_single('vision/data/raw/example.jpg')
    print(json.dumps(out, indent=2))
except Exception:
    traceback.print_exc()
