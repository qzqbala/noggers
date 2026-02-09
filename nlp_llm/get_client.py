"""Return a pluggable LLM client.

By default this returns the `MockClient` for offline testing. If you set
environment variables `LLM_PROVIDER` and `LLM_API_KEY` you can extend this
module to instantiate a real API-backed client.
"""
import os
from typing import Any, Iterable

from .mock_client import MockClient
from .openai_client import OpenAIClient


def _try_load_env_from_files(paths: Iterable[str]) -> None:
    """Try to load simple KEY=VALUE lines from candidate files into os.environ.

    This is a convenience for local development when users put keys into
    `.env` or `.env.example`. We only set variables that are not already in
    the environment.
    """
    for p in paths:
        try:
            if not os.path.exists(p):
                continue
            with open(p, 'r', encoding='utf-8') as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and (k not in os.environ):
                        os.environ[k] = v
        except Exception:
            continue


def get_client() -> Any:
    # Accept multiple env var names for flexibility
    provider = os.environ.get("LLM_PROVIDER", "auto").lower()

    # Ensure we try to pick up keys from local .env files as a convenience
    # NOTE: do not auto-load `.env.example` as it may contain placeholders.
    _try_load_env_from_files([".env", "nlp_llm/.env"])

    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")

    # If explicit provider=openai or an API key is present, instantiate OpenAI client
    if provider in ("openai", "auto") and api_key:
        try:
            return OpenAIClient(api_key=api_key)
        except Exception:
            return MockClient()

    return MockClient()


__all__ = ["get_client"]
