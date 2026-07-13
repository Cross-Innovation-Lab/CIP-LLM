from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from code.experiment.client import LLMClient, SamplingParams, _model_id_matches, _resolve_model_id


class _FakeModelsAPI:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids

    def list(self):
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self._ids])


class _FakeOpenAI:
    model_ids: list[str] = []

    def __init__(self, *args, **kwargs) -> None:
        self.models = _FakeModelsAPI(self.model_ids)


class ClientPreflightTests(unittest.TestCase):
    def test_model_match_exact(self) -> None:
        self.assertTrue(_model_id_matches("gemma-3-27b-it", "gemma-3-27b-it"))

    def test_model_match_suffix(self) -> None:
        self.assertTrue(_model_id_matches("gemma-3-27b-it", "/data/LLM/gemma-3-27b-it"))

    def test_preflight_raises_on_model_mismatch(self) -> None:
        _FakeOpenAI.model_ids = ["/data/LLM/GLM-4-32B-0414"]
        with patch("code.experiment.client.OpenAI", _FakeOpenAI):
            client = LLMClient(base_url="http://localhost:8002/v1", model="gemma-3-27b-it")
            with self.assertRaises(RuntimeError):
                client.preflight_check(timeout=0.1, max_retries=1)

    def test_preflight_passes_on_matching_model(self) -> None:
        _FakeOpenAI.model_ids = ["/data/LLM/gemma-3-27b-it"]
        with patch("code.experiment.client.OpenAI", _FakeOpenAI):
            client = LLMClient(base_url="http://localhost:8001/v1", model="gemma-3-27b-it")
            client.preflight_check(timeout=0.1, max_retries=1)
            self.assertEqual(client.request_model, "/data/LLM/gemma-3-27b-it")

    def test_resolve_model_id_exact(self) -> None:
        resolved = _resolve_model_id("gemma-3-27b-it", ["gemma-3-27b-it"])
        self.assertEqual(resolved, "gemma-3-27b-it")

    def test_resolve_model_id_suffix(self) -> None:
        resolved = _resolve_model_id("gemma-3-27b-it", ["/data/LLM/gemma-3-27b-it"])
        self.assertEqual(resolved, "/data/LLM/gemma-3-27b-it")

    def test_chat_passes_sampling_params_to_api(self) -> None:
        captured: dict = {}

        def fake_create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        with patch("code.experiment.client.OpenAI", return_value=fake_client):
            client = LLMClient(base_url="http://localhost:8001/v1", model="gemma-3-27b-it")
            client.request_model = "gemma-3-27b-it"
            out = client.chat(
                [{"role": "user", "content": "hi"}],
                params=SamplingParams(temperature=0.5, top_p=0.85, max_tokens=128),
                max_retries=1,
            )

        self.assertEqual(out, "ok")
        self.assertEqual(captured["temperature"], 0.5)
        self.assertEqual(captured["top_p"], 0.85)
        self.assertEqual(captured["max_tokens"], 128)


if __name__ == "__main__":
    unittest.main()
