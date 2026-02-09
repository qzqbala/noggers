"""
Vision module configuration and constants.

Centralizes all hyperparameters, thresholds, and paths for reproducibility
and easy tuning without code changes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# ============================================================================
# Image Processing Configuration
# ============================================================================

@dataclass
class ImageConfig:
    """Image preprocessing and quality assessment parameters."""
    
    # Preprocessing
    input_size: Tuple[int, int] = (224, 224)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    
    # Image quality assessment thresholds
    blur_threshold: float = 20.0  # Laplacian variance
    noise_threshold: float = 0.15  # High-frequency energy ratio
    brightness_min: float = 50    # Min mean pixel intensity
    brightness_max: float = 200   # Max mean pixel intensity
    contrast_min: float = 30      # Min standard deviation


# ============================================================================
# Model Architecture Configuration
# ============================================================================

@dataclass
class BackboneConfig:
    """CNN backbone architecture parameters."""
    
    # Layer dimensions
    initial_channels: int = 32
    mid_channels: int = 64
    final_channels: int = 128
    
    # Regularization
    dropout_rate: float = 0.2


@dataclass
class HeadConfig:
    """Classification head parameters."""
    
    # Hidden dimensions for MLP head
    hidden_dim: int = 256
    dropout_rate: float = 0.3
    use_batch_norm: bool = True


@dataclass
class ModelConfig:
    """Complete model architecture configuration."""
    
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    
    # Detection semantics
    detection_type: str = "multilabel"  # multilabel | multiclass


# ============================================================================
# Detection Configuration
# ============================================================================

@dataclass
class DetectionConfig:
    """Disease detection and confidence parameters."""
    
    # Detection thresholds
    detection_threshold: float = 0.5  # Raw probability threshold
    high_confidence_threshold: float = 0.7
    low_confidence_threshold: float = 0.3
    
    # Uncertainty quantification
    compute_uncertainty: bool = True
    uncertainty_method: str = "entropy"  # entropy | variance | epistemic
    
    # Output filtering
    min_detections: int = 0
    max_detections: int = 10
    filter_low_confidence: bool = True


# ============================================================================
# Inference Configuration
# ============================================================================

@dataclass
class InferenceConfig:
    """Inference-time parameters."""
    
    # Batch processing
    batch_size: int = 1
    
    # Device and precision
    use_cuda: bool = True
    mixed_precision: bool = False  # AMP (Automatic Mixed Precision)
    
    # Performance
    num_workers: int = 2
    pin_memory: bool = True
    
    # Validation
    compute_image_quality: bool = True
    log_inference_time: bool = True


# ============================================================================
# Path Configuration
# ============================================================================

@dataclass
class PathConfig:
    """Centralized path configuration."""
    
    # Root directory
    vision_root: Path = Path(__file__).parent
    
    # Data
    data_root: Path = vision_root / "data"
    raw_data_dir: Path = data_root / "raw"
    splits_dir: Path = data_root / "splits"
    
    # Models
    models_root: Path = vision_root / "models"
    checkpoints_dir: Path = models_root / "checkpoints"
    
    # Logs and outputs
    logs_dir: Path = vision_root / "logs"
    outputs_dir: Path = vision_root / "outputs"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Global Configuration Instances
# ============================================================================

IMAGE_CONFIG = ImageConfig()
MODEL_CONFIG = ModelConfig()
DETECTION_CONFIG = DetectionConfig()
INFERENCE_CONFIG = InferenceConfig()
PATH_CONFIG = PathConfig()

# Convenience function to get all configs
def get_all_configs():
    """Return all configuration objects."""
    return {
        "image": IMAGE_CONFIG,
        "model": MODEL_CONFIG,
        "detection": DETECTION_CONFIG,
        "inference": INFERENCE_CONFIG,
        "paths": PATH_CONFIG,
    }
