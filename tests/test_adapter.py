"""Unit tests for nlp_llm adapter module."""
import pytest
from nlp_llm.adapter import map_llm_output_to_actions


def test_map_llm_output_basic():
    """Test basic mapping of LLM JSON to action plan."""
    llm_json = {
        "plant_status": "At risk",
        "data_summary": "Test data",
        "explanation": "Test explanation",
        "recommended_actions": ["Action 1", "Action 2"],
        "confidence_level": "high",
        "reason": "Test reason"
    }
    
    result = map_llm_output_to_actions(llm_json)
    
    assert result["plant_status"] == "At risk"
    assert result["summary"] == "Test data"
    assert len(result["actions"]) == 2
    assert result["actions"][0]["description"] == "Action 1"
    # High confidence elevates default priority from 'medium' to 'high'
    assert result["actions"][0]["priority"] == "high"
    assert result["actions"][0]["confidence"] == "high"


def test_map_llm_output_with_high_confidence():
    """Test action priority escalates for high-confidence recommendations."""
    llm_json = {
        "plant_status": "Infected",
        "data_summary": "Clear infection",
        "recommended_actions": ["Immediately remove infected leaves", "Apply fungicide"],
        "confidence_level": "high",
    }
    
    result = map_llm_output_to_actions(llm_json)
    
    # "Immediately" keyword should elevate priority
    assert result["actions"][0]["priority"] == "high"  # Contains "Immediately"
    assert result["actions"][0]["confidence"] == "high"
    assert result["actions"][1]["priority"] == "high"  # High confidence elevates baseline


def test_map_llm_output_with_low_confidence():
    """Test that low confidence generates followup."""
    llm_json = {
        "plant_status": "Cannot assess",
        "recommended_actions": ["Monitor plant"],
        "confidence_level": "low",
    }
    
    result = map_llm_output_to_actions(llm_json)
    
    assert len(result["followups"]) > 0
    assert "more sensor readings" in result["followups"][0].lower()


def test_map_llm_output_empty_actions():
    """Test mapping when no actions recommended."""
    llm_json = {
        "plant_status": "Healthy",
        "recommended_actions": [],
        "confidence_level": "high",
    }
    
    result = map_llm_output_to_actions(llm_json)
    
    assert len(result["actions"]) == 0
    assert result["plant_status"] == "Healthy"
    assert len(result["followups"]) == 0


def test_map_llm_output_missing_fields():
    """Test handling of missing fields in LLM output."""
    llm_json = {
        "plant_status": "Unknown",
    }
    
    result = map_llm_output_to_actions(llm_json)
    
    assert result["plant_status"] == "Unknown"
    assert result["summary"] == ""
    assert len(result["actions"]) == 0
