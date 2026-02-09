"""
Image preprocessing for plant disease detection.

Handles loading, resizing, and normalizing images to match model expectations.
Uses ImageNet normalization statistics for transfer learning compatibility.
"""

import logging
from pathlib import Path
from typing import Union
import torch
import torchvision.transforms as transforms
from PIL import Image

from vision.config import IMAGE_CONFIG

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Standardized image preprocessing pipeline.
    
    Handles:
    - Loading images from various sources (path, PIL, tensor)
    - Resizing to model input dimensions
    - Normalization with ImageNet statistics
    """
    
    def __init__(self, config=None):
        """
        Initialize preprocessor.
        
        Args:
            config: ImageConfig with preprocessing parameters
        """
        self.config = config or IMAGE_CONFIG
        
        # Build transformation pipeline
        self.transform = transforms.Compose([
            transforms.Resize(self.config.input_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.config.input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config.normalize_mean,
                std=self.config.normalize_std
            )
        ])
        
        logger.debug(
            f"Initialized ImagePreprocessor with size {self.config.input_size} "
            f"and ImageNet normalization"
        )
    
    def preprocess(self, image: Union[str, Path, Image.Image]) -> torch.Tensor:
        """
        Preprocess a single image.
        
        Args:
            image: Path (str/Path) or PIL Image
        
        Returns:
            tensor: [1, 3, H, W] preprocessed image tensor
        
        Raises:
            FileNotFoundError: If image path doesn't exist
            ValueError: If image cannot be loaded
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            try:
                pil_image = Image.open(image_path).convert("RGB")
                logger.debug(f"Loaded image from {image_path}")
            except Exception as e:
                raise ValueError(f"Failed to load image from {image_path}: {e}")
        
        elif isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        
        else:
            raise TypeError(
                f"Expected str, Path, or PIL Image, got {type(image)}"
            )
        
        # Apply transforms
        tensor = self.transform(pil_image)
        
        # Add batch dimension: [3, H, W] -> [1, 3, H, W]
        tensor = tensor.unsqueeze(0)
        
        if tensor.shape != (1, 3, *self.config.input_size):
            raise RuntimeError(
                f"Unexpected tensor shape after preprocessing: {tensor.shape}"
            )
        
        return tensor
    
    def preprocess_batch(
        self,
        images: list
    ) -> torch.Tensor:
        """
        Preprocess multiple images.
        
        Args:
            images: List of image paths or PIL Images
        
        Returns:
            tensor: [batch_size, 3, H, W] preprocessed images
        """
        tensors = [self.preprocess(img) for img in images]
        return torch.cat(tensors, dim=0)


# Global singleton instance
_preprocessor = None

def get_preprocessor() -> ImagePreprocessor:
    """Get or create global preprocessor instance."""
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = ImagePreprocessor()
    return _preprocessor


def preprocess_image(image: Union[str, Path, Image.Image]) -> torch.Tensor:
    """
    Convenience function: preprocess single image with default config.
    
    Args:
        image: Image path or PIL Image
    
    Returns:
        tensor: [1, 3, H, W]
    """
    return get_preprocessor().preprocess(image)
