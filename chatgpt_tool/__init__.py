"""chatgpt_tool package

Lightweight wrapper around the OpenAI Python package for ChatGPT-style completions.
"""

from .client import ChatGPTClient, create_client

__all__ = ["ChatGPTClient", "create_client"]
