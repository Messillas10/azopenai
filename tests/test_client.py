"""
test_client.py
--------------
Unit tests for azopenai.client.OpenAIClient
"""

import pytest
from unittest.mock import patch, MagicMock


class TestOpenAIClientInit:

    def test_raises_if_missing_api_key(self):
        with patch.dict("os.environ", {"AZOPENAI_APIKEY": "", "AZURE_OPENAI_ENDPOINT": "https://test.azure.com"}):
            with patch("azopenai.client.AZ_OPENAI_KEY", ""):
                with patch("azopenai.client.AZURE_OPENAI_ENDPOINT", "https://test.azure.com"):
                    from azopenai.client import OpenAIClient
                    with pytest.raises(ValueError, match="Missing"):
                        OpenAIClient()

    def test_raises_if_missing_endpoint(self):
        with patch("azopenai.client.AZ_OPENAI_KEY", "fake-key"):
            with patch("azopenai.client.AZURE_OPENAI_ENDPOINT", ""):
                from azopenai.client import OpenAIClient
                with pytest.raises(ValueError, match="Missing"):
                    OpenAIClient()

    def test_init_success(self):
        with patch("azopenai.client.AZ_OPENAI_KEY", "fake-key"):
            with patch("azopenai.client.AZURE_OPENAI_ENDPOINT", "https://test.azure.com"):
                with patch("azopenai.client.AzureOpenAI"):
                    from azopenai.client import OpenAIClient
                    client = OpenAIClient()
                    assert client is not None


class TestCallResponses:

    def _make_client(self):
        with patch("azopenai.client.AZ_OPENAI_KEY", "fake-key"):
            with patch("azopenai.client.AZURE_OPENAI_ENDPOINT", "https://test.azure.com"):
                with patch("azopenai.client.AzureOpenAI"):
                    from azopenai.client import OpenAIClient
                    return OpenAIClient()

    def test_max_output_renamed_to_max_tokens(self):
        client = self._make_client()
        mock_response = MagicMock()
        client.client.chat.completions.create = MagicMock(return_value=mock_response)

        client.call_responses(
            messages=[{"role": "user", "content": "test"}],
            max_output=500,
        )

        call_kwargs = client.client.chat.completions.create.call_args[1]
        assert "max_tokens" in call_kwargs
        assert "max_output" not in call_kwargs
        assert call_kwargs["max_tokens"] == 500

    def test_model_injected_if_missing(self):
        client = self._make_client()
        client.deployment = "gpt-4.1-nano"
        mock_response = MagicMock()
        client.client.chat.completions.create = MagicMock(return_value=mock_response)

        client.call_responses(messages=[{"role": "user", "content": "test"}])

        call_kwargs = client.client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4.1-nano"

    def test_model_not_overridden_if_provided(self):
        client = self._make_client()
        client.deployment = "gpt-4.1-nano"
        mock_response = MagicMock()
        client.client.chat.completions.create = MagicMock(return_value=mock_response)

        client.call_responses(
            messages=[{"role": "user", "content": "test"}],
            model="gpt-4.1-mini",
        )

        call_kwargs = client.client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4.1-mini"
