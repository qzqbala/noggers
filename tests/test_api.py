"""Integration tests for the FastAPI /qa endpoint."""
import pytest
import json
from pathlib import Path
from fastapi.testclient import TestClient
from vision.api.server import app


@pytest.fixture
def client():
    """Return a test client for the FastAPI app."""
    return TestClient(app)


def test_health_endpoint(client):
    """Test the /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint_no_file(client):
    """Test /predict endpoint without image (should fail)."""
    response = client.post("/predict")
    assert response.status_code == 422  # Validation error


def test_qa_endpoint_no_inputs(client):
    """Test /qa endpoint without image or sensors (should still work with sensors=None, vision=None)."""
    response = client.post("/qa", params={"question": "Is the plant healthy?"})
    assert response.status_code == 200
    
    data = response.json()
    assert "plant_context" in data
    assert "llm_answer" in data
    assert "action_plan" in data


def test_qa_endpoint_with_invalid_sensors_json(client):
    """Test /qa with malformed sensors JSON."""
    response = client.post(
        "/qa",
        params={
            "question": "Is the plant healthy?",
            "sensors_json": "not valid json"
        }
    )
    assert response.status_code == 400


def test_qa_endpoint_response_structure(client):
    """Test /qa response includes required fields."""
    response = client.post(
        "/qa",
        params={
            "question": "What is the plant status?",
            "sensors_json": json.dumps({
                "soil_moisture": 20.0,
                "humidity": 50.0,
                "air_temperature": 25.0,
                "light_lux": 5000.0
            })
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Check required fields
    assert "plant_context" in data
    assert "llm_answer" in data
    assert "action_plan" in data
    
    # Check LLM answer is valid JSON
    llm_answer = data["llm_answer"]
    parsed = json.loads(llm_answer)
    assert "plant_status" in parsed
    assert "confidence_level" in parsed
