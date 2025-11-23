# chatgpt_tool

Minimal wrapper around the OpenAI `openai` Python package for ChatGPT-style usage.

Requirements
- Python 3.8+
- `openai` package to call the real API (for tests this package is not required).

Install

Install runtime dependency if you plan to call the real API:

```bash
pip install openai
```

Usage

Set your API key in the environment or pass it to the client directly:

```python
from chatgpt_tool import create_client

client = create_client()  # reads OPENAI_API_KEY
resp = client.send_message("Say hello in one sentence.")
print(resp)
```

Testing

Unit tests are written with the standard library `unittest`. Tests inject a fake `openai` module, so you don't need the real package to run them.

Run tests:

```bash
python3 -m unittest discover -v
```
