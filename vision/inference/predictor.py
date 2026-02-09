"""End-to-end predictor using refactored components.

This module wires the preprocessor, model, quality assessor, and postprocessor
to provide a stable inference API.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import torch

from vision.models.model import PlantDiseaseModel
from vision.inference.preprocess import get_preprocessor
from vision.inference.postprocess import OutputPostprocessor
from vision.inference.quality_assessor import ImageQualityAssessor
from vision.config import PATH_CONFIG


class Predictor:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # class names should be provided by dataset or caller
        self.class_names = class_names or []

        # Load model
        checkpoint_path = checkpoint_path or str(PATH_CONFIG.checkpoints_dir / "sanity.pt")
        self.model = None
        self._load_model(checkpoint_path)

        # Components
        self.preprocessor = get_preprocessor()
        self.postprocessor = OutputPostprocessor()
        self.quality = ImageQualityAssessor()

    def _load_model(self, checkpoint_path: str):
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # If class_names are unknown, attempt to load minimal model with placeholder
        num_classes = max(1, len(self.class_names))
        self.model = PlantDiseaseModel(num_classes=num_classes).to(self.device)

        state = torch.load(checkpoint_path, map_location=self.device)
        # allow checkpoints that are full state_dict or a wrapper
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        try:
            self.model.load_state_dict(state)
        except Exception:
            # Try non-strict load for compatibility with checkpoints that
            # may have slightly different naming or missing keys.
            try:
                self.model.load_state_dict(state, strict=False)
            except Exception:
                # If loading fails, continue with randomly initialized weights
                import warnings

                warnings.warn(
                    f"Failed to load checkpoint exactly from {checkpoint_path}; continuing with initialized model."
                )
        self.model.eval()

    @torch.no_grad()
    def predict_single(self, image, threshold: Optional[float] = None) -> dict:
        """Run inference on a single image.

        Returns a dict with keys: detections, model_uncertainty, image_quality, inference_time
        """
        start = time.time()

        # image quality
        try:
            quality, q_conf = self.quality.assess_quality(image)
        except Exception:
            quality, q_conf = "unknown", 0.0

        # preprocess
        x = self.preprocessor.preprocess(image).to(self.device)

        # forward
        logits = self.model(x)

        # postprocess
        detections, uncertainty = self.postprocessor.postprocess(logits, self.class_names, threshold=threshold)

        elapsed = time.time() - start

        return {
            "detections": detections,
            "model_uncertainty": float(uncertainty),
            "image_quality": {"level": quality, "confidence": float(q_conf)},
            "inference_time_s": float(elapsed),
        }


__all__ = ["Predictor"]
