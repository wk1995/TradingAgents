import os
import sys
import types
import unittest
from unittest.mock import patch

for module_name, class_name in (
    ("langchain_openai", "ChatOpenAI"),
    ("langchain_anthropic", "ChatAnthropic"),
    ("langchain_google_genai", "ChatGoogleGenerativeAI"),
):
    if module_name not in sys.modules:
        module = types.ModuleType(module_name)
        setattr(module, class_name, type(class_name, (), {}))
        sys.modules[module_name] = module

from tradingagents.llm_clients import create_llm_client
from tradingagents.llm_clients.openai_client import OpenAIClient
from tradingagents.llm_clients.validators import validate_model


class DummyChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class LLMProviderSupportTests(unittest.TestCase):
    def test_factory_supports_deepseek_provider(self):
        client = create_llm_client("deepseek", "deepseek-chat")
        self.assertIsInstance(client, OpenAIClient)
        self.assertEqual(client.provider, "deepseek")

    def test_factory_supports_xiaomi_mimo_aliases(self):
        client = create_llm_client("xiaomi_mimo", "mimo-v2-pro")
        self.assertIsInstance(client, OpenAIClient)
        self.assertEqual(client.provider, "mimo")

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI", DummyChatOpenAI)
    def test_deepseek_uses_default_base_url_and_api_key_env(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "deepseek-test-key"}, clear=False):
            llm = OpenAIClient("deepseek-chat", provider="deepseek").get_llm()

        self.assertEqual(llm.kwargs["base_url"], "https://api.deepseek.com/v1")
        self.assertEqual(llm.kwargs["api_key"], "deepseek-test-key")
        self.assertEqual(llm.kwargs["model"], "deepseek-chat")
        self.assertNotIn("use_responses_api", llm.kwargs)

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI", DummyChatOpenAI)
    def test_explicit_base_url_overrides_provider_default(self):
        llm = OpenAIClient(
            "deepseek-chat",
            provider="deepseek",
            base_url="https://proxy.example/v1",
            api_key="override-key",
        ).get_llm()

        self.assertEqual(llm.kwargs["base_url"], "https://proxy.example/v1")
        self.assertEqual(llm.kwargs["api_key"], "override-key")

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI", DummyChatOpenAI)
    def test_mimo_uses_default_base_url_and_api_key_env(self):
        with patch.dict(os.environ, {"MIMO_API_KEY": "mimo-test-key"}, clear=False):
            llm = OpenAIClient("mimo-v2-pro", provider="mimo").get_llm()

        self.assertEqual(llm.kwargs["base_url"], "https://api.xiaomimimo.com/v1")
        self.assertEqual(llm.kwargs["api_key"], "mimo-test-key")
        self.assertEqual(llm.kwargs["model"], "mimo-v2-pro")

    def test_model_validators_cover_new_providers(self):
        self.assertTrue(validate_model("deepseek", "deepseek-chat"))
        self.assertTrue(validate_model("deepseek", "deepseek-reasoner"))
        self.assertTrue(validate_model("mimo", "mimo-v2-pro"))
        self.assertTrue(validate_model("mimo", "mimo-v2-flash"))
        self.assertFalse(validate_model("mimo", "unknown-model"))


if __name__ == "__main__":
    unittest.main()
