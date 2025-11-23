"""Simple ChatGPT client that uses the `openai` package.

Design:
- Reads API key from constructor or environment variable `OPENAI_API_KEY`.
- Provides `send_message` which accepts either a single `prompt` or a list of `messages`.
- Returns the assistant text from the OpenAI response.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional, Dict, Any

try:
    import openai
except Exception:  # keep import at module level; tests will inject fake module into sys.modules
    openai = None  # type: ignore

# Attempt to load environment variables from a .env file if python-dotenv is available.
# This is optional; if python-dotenv is not installed we'll silently continue.
try:
    from dotenv import load_dotenv, find_dotenv  # type: ignore
    # Try to find a .env file in the repository tree (project root) and load it.
    # If none is found, load_dotenv will silently continue.
    dotenv_path = find_dotenv()
    if dotenv_path:
        load_dotenv(dotenv_path)
except Exception:
    # Missing python-dotenv or other issue; continue without failing.
    pass


class ChatGPTClient:
    """A small wrapper around the OpenAI ChatCompletion API.

    Usage:
        client = ChatGPTClient()
        out = client.send_message("Hello, world")
    """

    def __init__(self,
                 api_key: Optional[str] = None,
                 model: str = "gpt-3.5-turbo",
                 timeout: int = 30):
        """Create a ChatGPTClient.

        Parameters:
            api_key: explicit API key to set (overrides env).
            model: model name to use.
            timeout: request timeout in seconds.
        """
        try:
            from dotenv import load_dotenv  # type: ignore

            dotenv_path = os.path.join(os.path.dirname(__file__), '..', '.env')
            load_dotenv(dotenv_path)
        except Exception:
            # If dotenv isn't installed or fails to load, fall back silently.
            pass
        # Determine API key order: explicit arg > OPENAI_API_KEY env var
        resolved_key = None
        if api_key:
            resolved_key = api_key
        else:
            resolved_key = os.environ.get("OPENAI_API_KEY")

        # store resolved key for later use; do not mutate openai package here
        # because different openai versions expect the key in different places.
        self.api_key = resolved_key
        # For older openai versions that read `openai.api_key`, set it now so
        # code paths that rely on it will work.
        if resolved_key and openai is not None and hasattr(openai, "api_key"):
            try:
                openai.api_key = resolved_key
            except Exception:
                # ignore failures setting attribute on the package
                pass

        self.model = model
        self.timeout = timeout

    def send_message(self,
                     prompt: Optional[str] = None,
                     messages: Optional[List[Dict[str, str]]] = None,
                     system: Optional[str] = None,
                     temperature: float = 0.7,
                     max_tokens: int = 150) -> str:
        """Send a message (or list of messages) to the ChatCompletion API and return assistant text.

        Parameters:
            prompt: single user message (if `messages` is not provided)
            messages: list of messages in the {role, content} format
            system: optional system prompt (prepended when using `prompt`)
            temperature: sampling temperature
            max_tokens: maximum tokens for completion

        Returns:
            str: assistant reply string

        Raises:
            RuntimeError: if the `openai` module is not available
            ValueError: if the response format is unexpected
        """
        if openai is None:
            raise RuntimeError("openai module is not available. Install the openai package or provide a compatible module in sys.modules for testing.")

        if messages is None:
            if prompt is None:
                raise ValueError("Either prompt or messages must be provided")
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

        # call the ChatCompletion API
        # Support both the old `openai.ChatCompletion.create` (pre-1.0)
        # and the new `OpenAI().chat.completions.create` interface (openai>=1.0)
        if hasattr(openai, "ChatCompletion"):
            # older interface
            # Ensure the package-level api_key is set for older openai versions
            if self.api_key and hasattr(openai, "api_key"):
                try:
                    openai.api_key = self.api_key
                    print("key added")
                except Exception:
                    pass
            
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.timeout,
            )
        elif hasattr(openai, "OpenAI"):
            # new interface
            # instantiate the client (if the package exposes it)
            # Pass the api_key explicitly to the OpenAI client if we resolved one.
            if self.api_key:
                client = openai.OpenAI(api_key=self.api_key)
            else:
                client = openai.OpenAI()
            # the new client organizes endpoints under `chat.completions`
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.timeout,
            )
        else:
            raise RuntimeError("openai module is not available or is an unsupported version")

        # support both the new and older response formats
        try:
            return resp["choices"][0]["message"]["content"]
        except Exception:
            try:
                return resp["choices"][0]["text"]
            except Exception:
                raise ValueError("Unexpected response format from OpenAI API: %r" % (resp,))

    def send_agent_message(self,
                          assistant_id: str,
                          prompt: str,
                          thread_id: Optional[str] = None,
                          timeout: int = 60) -> str:
        """
        Send a message to a ChatGPT Agent (OpenAI Assistants API).

        Parameters:
            assistant_id: The ID of the assistant (agent) to use.
            prompt: The user message to send.
            thread_id: Optional thread ID to continue a conversation. If not provided, a new thread is created.
            timeout: Timeout for the run.

        Returns:
            str: The agent's reply.
        """
        if openai is None:
            raise RuntimeError("openai module is not available. Install the openai package.")

        # Use the new OpenAI client if available
        if hasattr(openai, "OpenAI"):
            client = openai.OpenAI(api_key=self.api_key) if self.api_key else openai.OpenAI()
            # Create or use a thread
            if thread_id is None:
                thread = client.beta.threads.create()
                thread_id = thread.id
            # Add the user message to the thread
            client.beta.threads.messages.create(
                thread_id=thread_id,
                role="user",
                content=prompt
            )
            # Run the assistant on the thread
            run = client.beta.threads.runs.create(
                thread_id=thread_id,
                assistant_id=assistant_id
            )
            # Poll for completion
            import time
            start = time.time()
            while True:
                run_status = client.beta.threads.runs.retrieve(
                    thread_id=thread_id,
                    run_id=run.id
                )
                if run_status.status == "completed":
                    break
                if time.time() - start > timeout:
                    raise TimeoutError("Agent run timed out.")
                time.sleep(1)
            # Get the latest message from the assistant
            messages = client.beta.threads.messages.list(thread_id=thread_id)
            # Find the last assistant message
            for msg in reversed(messages.data):
                if msg.role == "assistant":
                    # OpenAI API returns content as a list of dicts with 'text' key
                    if msg.content and hasattr(msg.content[0], "text"):
                        return msg.content[0].text.value
                    else:
                        return str(msg.content)
            raise ValueError("No assistant reply found.")
        else:
            raise RuntimeError("OpenAI Agent API requires openai>=1.0.0.")


def create_client(api_key: Optional[str] = None, model: str = "gpt-3.5-turbo", timeout: int = 30) -> ChatGPTClient:
    """Helper to create a ChatGPTClient quickly."""
    return ChatGPTClient(api_key=api_key, model=model, timeout=timeout)
