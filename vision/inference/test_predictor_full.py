import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
from vision.inference.predictor import Predictor


def test_predictor_basic_run():
    # Use existing checkpoint (may warn if incompatible) and provide class names
    p = Predictor(checkpoint_path=None, class_names=['disease_a','disease_b'])
    img = Image.new('RGB',(224,224),(120,120,120))
    out = p.predict_single(img)
    assert 'detections' in out
    assert 'model_uncertainty' in out
    assert 'image_quality' in out


if __name__ == '__main__':
    print('Running full predictor test...')
    test_predictor_basic_run()
    print('predictor OK')
