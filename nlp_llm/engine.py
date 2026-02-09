from pathlib import Path
import json
import re
import os
from typing import Any
from datetime import datetime

from nlp_llm.get_client import get_client
from nlp_llm.schemas import LLMOutput

class LLMQAEngine:
    def __init__(self, client):
        self.client = client
        prompt_dir = Path(__file__).parent / "prompts"
        self.system_prompt = (prompt_dir / "system.txt").read_text()
        self.policy_prompt = (prompt_dir / "policy.txt").read_text()
        self.reasoning_prompt = (prompt_dir / "reasoning.txt").read_text()
        self.context_prompt = (prompt_dir / "context.txt").read_text()
        self.output_prompt = (prompt_dir / "output.txt").read_text()

    def _validate_output_template(self, text: str) -> bool:
        """Quick structural check that required headings exist in the LLM output."""
        required = ["**Plant status:**", "**Data summary:**", "**Explanation:**", "**Recommended actions:**", "**Confidence level:**"]
        return all(r in text for r in required)

    def answer(self, context: dict, question: str) -> str:
        # Serialize datetime objects to ISO format strings for JSON
        def serialize_datetime(obj):
            if isinstance(obj, datetime):
                return obj.isoformat() + "Z"
            raise TypeError(f"Type {type(obj)} not serializable")
        
        context_json = json.dumps(context, indent=2, default=serialize_datetime)
        # Format context and question into the context prompt safely
        try:
            context_section = self.context_prompt.format(context=context_json, question=question)
        except Exception:
            # Fallback: only format context
            context_section = self.context_prompt.format(context=context_json)

        full_prompt = f"""
{self.system_prompt}

{self.policy_prompt}

{self.reasoning_prompt}

{context_section}

USER QUESTION:
{question}

{self.output_prompt}
"""

        # If a real LLM API key is configured, add a brief final instruction
        # enforcing strict JSON-only output to improve parseability and safety.
        if os.environ.get("LLM_API_KEY"):
            json_enforce = (
                "\nIMPORTANT: Return ONLY a single JSON object with keys: "
                "plant_status, data_summary, explanation, recommended_actions (array), "
                "confidence_level (one of 'low','medium','high'), and optional reason. "
                "Do not include any extra text outside the JSON object."
            )
            full_prompt += json_enforce

        # Prefer the explicitly provided client; otherwise get a client via selector
        client = self.client if getattr(self, "client", None) is not None else get_client()

        result = client.generate(full_prompt)

        # Try to extract JSON block from result
        json_text = None
        m = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", result, re.IGNORECASE)
        if m:
            json_text = m.group(1)
        else:
            m2 = re.search(r"(\{[\s\S]*\})", result)
            if m2:
                json_text = m2.group(1)

        if json_text:
            try:
                parsed = json.loads(json_text)
                validated = LLMOutput.parse_obj(parsed)
                return validated.json()
            except Exception:
                # fall back to heading check below
                pass

        # If JSON parsing/validation failed, perform simple heading-based validation
        try:
            if not self._validate_output_template(result):
                warning = "[WARNING: LLM output missing required sections; returning raw text]\n\n"
                return warning + result
        except Exception:
            return result

        return result
