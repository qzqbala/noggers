class LLMClient:
    def __init__(self, api_client):
        self.api = api_client

    def generate(self, prompt: str) -> str:
        return self.api.chat(prompt)