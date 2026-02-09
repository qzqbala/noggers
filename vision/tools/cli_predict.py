#!/usr/bin/env python
"""CLI for running vision inference using the refactored Predictor.

Usage examples:

python vision/tools/cli_predict.py vision/data/raw/example.jpg
python vision/tools/cli_predict.py --checkpoint vision/models/checkpoints/sanity.pt vision/data/raw/example.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ensure repo root is importable when running script from anywhere
# If the script is executed from repo root this is a no-op; otherwise insert
# the parent directory that contains the top-level package folders.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.inference.predictor import Predictor


def infer_single(predictor: Predictor, image_path: Path, threshold: float | None):
    try:
        out = predictor.predict_single(str(image_path), threshold=threshold)
    except Exception as e:
        out = {"error": str(e)}
    return out


def main():
    p = argparse.ArgumentParser(description="Run vision inference on one or more images")
    p.add_argument("images", nargs="+", help="Image path(s) to run inference on")
    p.add_argument("--checkpoint", help="Path to model checkpoint", default=None)
    p.add_argument("--classes-dir", help="Optional directory with class subfolders to infer class names", default=None)
    p.add_argument("--threshold", type=float, help="Detection threshold override", default=None)
    p.add_argument("--output", help="Save JSON output to this file", default=None)
    args = p.parse_args()

    # infer class names if requested
    class_names = None
    if args.classes_dir:
        cd = Path(args.classes_dir)
        if cd.exists() and cd.is_dir():
            class_names = sorted([d.name for d in cd.iterdir() if d.is_dir()])

    predictor = Predictor(checkpoint_path=args.checkpoint, class_names=class_names)

    results = {}
    for im in args.images:
        im_path = Path(im)
        if not im_path.exists():
            results[str(im_path)] = {"error": "image not found"}
            continue
        results[str(im_path)] = infer_single(predictor, im_path, args.threshold)

    out_text = json.dumps(results, indent=2)
    print(out_text)

    if args.output:
        Path(args.output).write_text(out_text)


if __name__ == "__main__":
    main()
