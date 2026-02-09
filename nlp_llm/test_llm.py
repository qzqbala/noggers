from engine import LLMQAEngine
from client import LLMClient

# Mock API client for testing
class MockAPI:
    def chat(self, prompt: str) -> str:
        """Simulates LLM response based on the full prompt."""
        # In production, this would call the actual LLM API
        return "Based on the provided context, the plant appears healthy."

engine = LLMQAEngine(LLMClient(MockAPI()))

fake_context = {
    "vision": {"detections": []},
    "sensors": {"risk_type": "ok", "stress_level": 0.1},
    "agreement": False,
    "explanation": "Sensor-based risk: ok."
}

print(engine.answer(fake_context, "Is my plant healthy?"))
