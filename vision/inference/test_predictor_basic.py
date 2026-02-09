import json
import sys
from pathlib import Path
# ensure repo root is on sys.path for direct script execution
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image
from vision.inference.postprocess import OutputPostprocessor
from vision.inference.preprocess import ImagePreprocessor


def test_postprocessor_basic():
    import torch
    post = OutputPostprocessor()
    logits = torch.randn(1, 3)
    detections, uncertainty = post.postprocess(logits, ['a','b','c'], threshold=0.0)
    assert isinstance(detections, list)
    assert 0.0 <= uncertainty <= 1.0


if __name__ == '__main__':
    print('Running basic tests...')
    test_postprocessor_basic()
    print('postprocessor OK')
    print('Creating sample image and running preprocessor...')
    img = Image.new('RGB',(224,224),(128,128,128))
    prep = ImagePreprocessor()
    t = prep.preprocess(img)
    print('preprocess OK', t.shape)
    print('All basic checks passed')
