from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm import CerebrasChatClient, LlmSettings, create_llm_provider
from llm.providers import CerebrasProvider, OpenAICompatibleProvider


os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


class FakeCerebrasCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="  Cerebras response  ")
                )
            ]
        )


class FakeCerebrasClient:
    def __init__(self) -> None:
        self.completions = FakeCerebrasCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


class LlmProviderTests(unittest.TestCase):
    def test_th_openai_compatible_endpoint_is_the_default_provider(self) -> None:
        settings = LlmSettings.from_environment({})
        provider = create_llm_provider(settings)

        self.assertEqual(settings.provider, "openai_compatible")
        self.assertEqual(settings.model, "gemma4-31b")
        self.assertEqual(
            settings.api_base,
            "https://your-llm-server.example/v1",
        )
        self.assertEqual(settings.api_key, "ignored")
        self.assertIsInstance(provider, OpenAICompatibleProvider)
        client = provider.create_chat_client()
        self.assertEqual(
            client.api_base,
            "https://your-llm-server.example/v1",
        )
        self.assertEqual(client.model, "gemma4-31b")
        self.assertEqual(client.api_key, "ignored")

    def test_dspy_uses_the_th_openai_compatible_route_by_default(self) -> None:
        provider = create_llm_provider(LlmSettings.from_environment({}))

        with patch("dspy.LM", return_value="lm") as constructor:
            result = provider.create_dspy_lm()

        self.assertEqual(result, "lm")
        self.assertEqual(constructor.call_args.args[0], "openai/gemma4-31b")
        self.assertEqual(
            constructor.call_args.kwargs["api_base"],
            "https://your-llm-server.example/v1",
        )
        self.assertEqual(constructor.call_args.kwargs["api_key"], "ignored")
        self.assertNotIn("reasoning_effort", constructor.call_args.kwargs)

    def test_cerebras_client_maps_provider_specific_parameters(self) -> None:
        fake_client = FakeCerebrasClient()
        settings = LlmSettings(
            provider="cerebras",
            model="gemma-4-31b",
            api_key="secret",
            temperature=0.2,
            top_p=1.0,
            max_completion_tokens=1_024,
            reasoning_effort="medium",
        )
        client = CerebrasChatClient(settings=settings, client=fake_client)

        output = client.complete(
            [{"role": "user", "content": "Why is fast inference important?"}],
            temperature=0.2,
        )

        self.assertEqual(output, "Cerebras response")
        request = fake_client.completions.calls[0]
        self.assertEqual(request["model"], "gemma-4-31b")
        self.assertEqual(request["max_completion_tokens"], 1_024)
        self.assertEqual(request["temperature"], 0.2)
        self.assertEqual(request["top_p"], 1.0)
        self.assertEqual(request["reasoning_effort"], "medium")
        self.assertFalse(request["stream"])

    def test_openai_compatible_provider_can_be_selected_by_environment(self) -> None:
        settings = LlmSettings.from_environment(
            {
                "LLM_PROVIDER": "openai-compatible",
                "LLM_API_BASE": "https://example.test/v1/",
                "LLM_API_KEY": "secret",
                "LLM_MODEL": "test-model",
            }
        )
        provider = create_llm_provider(settings)

        self.assertEqual(settings.provider, "openai_compatible")
        self.assertEqual(settings.api_base, "https://example.test/v1")
        self.assertIsInstance(provider, OpenAICompatibleProvider)

    def test_dspy_uses_the_cerebras_litellm_route(self) -> None:
        settings = LlmSettings(
            provider="cerebras",
            model="gemma-4-31b",
            api_key="secret",
        )
        provider = CerebrasProvider(settings)

        with patch("dspy.LM", return_value="lm") as constructor:
            result = provider.create_dspy_lm()

        self.assertEqual(result, "lm")
        self.assertEqual(constructor.call_args.args[0], "cerebras/gemma-4-31b")
        self.assertEqual(constructor.call_args.kwargs["api_key"], "secret")
        self.assertEqual(
            constructor.call_args.kwargs["reasoning_effort"], "medium"
        )

    def test_missing_cerebras_key_fails_only_when_a_request_is_sent(self) -> None:
        client = CerebrasChatClient(
            LlmSettings(provider="cerebras", model="gemma-4-31b")
        )

        with self.assertRaisesRegex(RuntimeError, "CEREBRAS_API_KEY"):
            client.complete([{"role": "user", "content": "question"}])


if __name__ == "__main__":
    unittest.main()
