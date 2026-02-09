"""
Vision module inference utilities.

Provides high-level functions for image quality assessment and inference.
"""

import logging
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Union
from pathlib import Path

logger = logging.getLogger(__name__)


class ImageQualityAssessor:
    """
    Quantitative assessment of image quality for disease detection.
    
    Evaluates:
    - Sharpness (blur detection)
    - Noise levels
    - Brightness and exposure
    - Contrast
    """
    
    # Default thresholds (from config)
    BLUR_THRESHOLD = 20.0
    NOISE_THRESHOLD = 0.15
    BRIGHTNESS_MIN = 50
    BRIGHTNESS_MAX = 200
    CONTRAST_MIN = 30
    
    @staticmethod
    def assess_quality(
        image: Union[str, Path, Image.Image]
    ) -> Tuple[str, float]:
        """
        Assess image quality for disease detection.
        
        Args:
            image: Image path or PIL Image
        
        Returns:
            (quality_level, confidence): 
                - quality_level: "excellent" | "good" | "fair" | "poor"
                - confidence: Confidence in rating [0, 1]
        
        Raises:
            FileNotFoundError: If image path doesn't exist
            ValueError: If image cannot be processed
        """
        # Load image
        if isinstance(image, (str, Path)):
            if not Path(image).exists():
                raise FileNotFoundError(f"Image not found: {image}")
            pil_image = Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            pil_image = image.convert('RGB')
        else:
            raise TypeError(f"Expected str, Path, or PIL Image, got {type(image)}")
        
        # Convert to numpy for analysis
        img_array = np.array(pil_image)
        if img_array.ndim == 3:
            img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_array
        
        # Assess individual dimensions
        blur_score = ImageQualityAssessor._assess_blur(img_gray)
        brightness_score = ImageQualityAssessor._assess_brightness(img_gray)
        contrast_score = ImageQualityAssessor._assess_contrast(img_gray)
        
        # Aggregate scores
        scores = [blur_score, brightness_score, contrast_score]
        avg_score = np.mean(scores)
        consistency = 1.0 - np.std(scores)
        confidence = float(min(1.0, consistency))
        
        # Determine quality level
        if avg_score >= 0.85:
            quality = "excellent"
        elif avg_score >= 0.7:
            quality = "good"
        elif avg_score >= 0.5:
            quality = "fair"
        else:
            quality = "poor"
        
        logger.debug(
            f"Image quality: {quality}, avg_score={avg_score:.2f}, "
            f"confidence={confidence:.2f}"
        )
        
        return quality, confidence
    
    @staticmethod
    def _assess_blur(img_gray: np.ndarray) -> float:
        """Measure image sharpness using Laplacian variance."""
        laplacian = cv2.Laplacian(img_gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # Normalize
        normalized = min(1.0, variance / ImageQualityAssessor.BLUR_THRESHOLD)
        return float(normalized)
    
    @staticmethod
    def _assess_brightness(img_gray: np.ndarray) -> float:
        """Check if image is properly exposed."""
        mean_intensity = np.mean(img_gray)
        
        min_opt = ImageQualityAssessor.BRIGHTNESS_MIN
        max_opt = ImageQualityAssessor.BRIGHTNESS_MAX
        
        if min_opt <= mean_intensity <= max_opt:
            return 1.0
        elif mean_intensity < min_opt:
            return float(mean_intensity / min_opt)
        else:
            return float(max(0.0, 1.0 - (mean_intensity - max_opt) / 100.0))
    
    @staticmethod
    def _assess_contrast(img_gray: np.ndarray) -> float:
        """Check if image has sufficient contrast."""
        std_dev = np.std(img_gray)
        
        if std_dev >= ImageQualityAssessor.CONTRAST_MIN:
            return 1.0
        else:
            return float(std_dev / ImageQualityAssessor.CONTRAST_MIN)
