"""Postprocessing utilities for vision inference.

Provides an OutputPostprocessor class that converts model logits into a
filtered list of detections and a normalized uncertainty score.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch

from vision.config import DETECTION_CONFIG


class OutputPostprocessor:
    """Convert logits -> detection list + uncertainty.

    Usage:
        post = OutputPostprocessor()
        detections, uncertainty = post.postprocess(logits, class_names)
    """

    def __init__(self, config=None):
        self.config = config or DETECTION_CONFIG

    def _sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def _entropy(self, probs: np.ndarray) -> float:
        # Shannon entropy normalized by number of classes
        eps = 1e-8
        probs = np.clip(probs, eps, 1.0 - eps)
        ent = -np.sum(probs * np.log(probs))
        # normalize to [0,1] by dividing by log(K)
        k = probs.size
        if k <= 1:
            return 0.0
        return float(ent / math.log(k))

    def postprocess(
        self,
        logits: torch.Tensor,
        class_names: List[str],
        threshold: float | None = None,
    ) -> Tuple[List[dict], float]:
        """Postprocess model logits.

        Args:
            logits: tensor [batch_size, num_classes] (only first sample used)
            class_names: list of class labels
            threshold: override detection threshold

        Returns:
            (detections, uncertainty)
            - detections: list of {disease, confidence}
            - uncertainty: float in [0,1]
        """
        if logits is None:
            return [], 1.0

        if logits.dim() == 2:
            probs = self._sigmoid(logits).cpu().numpy()[0]
        else:
            probs = self._sigmoid(logits.unsqueeze(0)).cpu().numpy()[0]

        thr = threshold if threshold is not None else self.config.detection_threshold

        # Build detections
        detections = []
        for idx, p in enumerate(probs):
            if p >= thr:
                label = class_names[idx] if idx < len(class_names) else f"class_{idx}"
                detections.append({
                    "disease": label,
                    "confidence": float(p),
                })

        # Optionally filter low-confidence detections
        if self.config.filter_low_confidence:
            detections = [
                d for d in detections
                if d["confidence"] >= self.config.low_confidence_threshold
            ]

        # Sort and limit
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        detections = detections[: self.config.max_detections]

        # Uncertainty measure
        uncertainty = self._entropy(probs) if self.config.compute_uncertainty else 0.0

        return detections, float(uncertainty)


__all__ = ["OutputPostprocessor"]
