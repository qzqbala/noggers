"""Unit tests for nlp_llm engine module."""
import pytest
import json
from nlp_llm.engine import LLMQAEngine
from nlp_llm.mock_client import MockClient
from nlp_llm.schemas import LLMOutput


def test_llm_engine_with_mock_client():
    """Test that engine parses mock client JSON correctly."""
    client = MockClient()
    engine = LLMQAEngine(client=client)
    
    context = {
        "vision": {
            "detections": [{"disease": "powdery_mildew", "confidence": 0.8}],
            "model_uncertainty": 0.2,
            "image_quality": {"level": "good"}
        },
        "sensors": {
            "stress_level": 0.6,
            "risk_type": "fungal",
            "explanation": "High humidity"
        }
    }
    
    answer = engine.answer(context, "Is the plant at risk?")
    
    # Should return valid JSON
    parsed = json.loads(answer)
    assert "plant_status" in parsed
    assert "recommended_actions" in parsed
    assert "confidence_level" in parsed


def test_llm_engine_output_schema():
    """Test that parsed LLM output validates against LLMOutput schema."""
    output_dict = {
        "plant_status": "At risk",
        "data_summary": "Vision + sensors suggest fungal infection",
        "explanation": "Combination of visual and environmental indicators",
        "recommended_actions": ["Improve ventilation", "Apply fungicide"],
        "confidence_level": "high",
        "reason": "Both data sources align"
    }
    
    # Should not raise validation error
    llm_output = LLMOutput(**output_dict)
    assert llm_output.plant_status == "At risk"
    assert len(llm_output.recommended_actions) == 2


def test_llm_engine_missing_field_validation():
    """Test that LLMOutput requires all fields."""
    incomplete_output = {
        "plant_status": "At risk",
        "confidence_level": "high"
    }
    
    # Should raise validation error for missing fields
    with pytest.raises(Exception):  # Pydantic ValidationError
        LLMOutput(**incomplete_output)


def test_llm_engine_json_extraction():
    """Test engine can extract JSON from various formats."""
    client = MockClient()
    engine = LLMQAEngine(client=client)
    
    context = {
        "vision": {"detections": []},
        "sensors": {"stress_level": 0.0}
    }
    
    answer = engine.answer(context, "Status?")
    
    # Should always return valid JSON for downstream processing
    try:
        parsed = json.loads(answer)
        assert isinstance(parsed, dict)
    except json.JSONDecodeError:
        pytest.fail("Engine did not return valid JSON")
