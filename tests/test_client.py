import sys
import types
import unittest


class FakeChatCompletion:
    @staticmethod
    def create(*args, **kwargs):
        # Return a structure similar to the OpenAI ChatCompletion response
        return {"choices": [{"message": {"content": "Hello from fake OpenAI"}}]}


class TestChatGPTClient(unittest.TestCase):
    def setUp(self):
        # Insert a fake openai module into sys.modules before importing the client
        fake_openai = types.ModuleType("openai")
        fake_openai.ChatCompletion = FakeChatCompletion
        fake_openai.api_key = None
        sys.modules["openai"] = fake_openai

    def tearDown(self):
        # remove fake module
        sys.modules.pop("openai", None)

    def test_send_message_with_prompt(self):
        # import the module after fake is in sys.modules
        from chatgpt_tool.client import ChatGPTClient

        client = ChatGPTClient()
        out = client.send_message(prompt="Hi")
        self.assertEqual(out, "Hello from fake OpenAI")

    def test_send_message_with_messages_list(self):
        from chatgpt_tool.client import ChatGPTClient

        client = ChatGPTClient()
        messages = [{"role": "user", "content": "Hi"}]
        out = client.send_message(messages=messages)
        self.assertEqual(out, "Hello from fake OpenAI")


if __name__ == "__main__":
    unittest.main()
