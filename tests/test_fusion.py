"""Unit tests for common fusion module."""
import pytest
from datetime import datetime
from common.fusion import fuse_context
from common.schemas import VisionOutput, DiseaseDetection, PlantState


def test_fuse_context_with_both_sources():
    """Test fusion when both vision and sensors are present."""
    vision = VisionOutput(
        detections=[DiseaseDetection(disease="powdery_mildew", confidence=0.8)],
        model_uncertainty=0.2,
        image_quality={"level": "good", "confidence": 0.9}
    )
    
    sensors = PlantState(
        timestamp=datetime.utcnow(),
        stress_level=0.6,
        risk_type="fungal",
        explanation="High humidity and warmth favor fungal growth"
    )
    
    result = fuse_context(vision, sensors)
    
    assert result.vision is not None
    assert result.sensors is not None
    # When data aligns (disease + fungal risk), agreement should be positive
    assert result.explanation is not None
    assert len(result.explanation) > 0


def test_fuse_context_vision_only():
    """Test fusion with only vision data."""
    vision = VisionOutput(
        detections=[DiseaseDetection(disease="leaf_spot", confidence=0.7)],
        model_uncertainty=0.3,
        image_quality={"level": "excellent"}
    )
    
    result = fuse_context(vision, sensors=None)
    
    assert result.vision is not None
    assert result.sensors is None
    assert result.explanation is not None


def test_fuse_context_sensors_only():
    """Test fusion with only sensor data."""
    sensors = PlantState(
        timestamp=datetime.utcnow(),
        stress_level=0.4,
        risk_type="drought",
        explanation="Low soil moisture"
    )
    
    result = fuse_context(vision=None, sensors=sensors)
    
    assert result.vision is None
    assert result.sensors is not None
    assert result.explanation is not None


def test_fuse_context_no_detections():
    """Test fusion when vision detects nothing."""
    vision = VisionOutput(
        detections=[],
        model_uncertainty=0.0,
        image_quality={"level": "excellent"}
    )
    
    sensors = PlantState(
        timestamp=datetime.utcnow(),
        stress_level=0.15,
        risk_type="drought",
        explanation="Low soil moisture"
    )
    
    result = fuse_context(vision, sensors)
    
    assert result.vision is not None
    assert len(result.vision.detections) == 0
    assert result.sensors is not None
