"""
test_chat.py
------------
Unit tests for azopenai.chat.chat_completion
"""

import json
import pytest
from unittest.mock import patch, MagicMock
from azopenai.chat import chat_completion


def _make_mock_response(content: dict) -> MagicMock:
    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps(content)
    return mock_response


class TestChatCompletion:

    def test_returns_dict_on_valid_response(self, sample_parsed_cv):
        mock_response = _make_mock_response({"results": [sample_parsed_cv]})

        with patch("azopenai.chat.OpenAIClient") as MockClient:
            MockClient.return_value.call_responses.return_value = mock_response
            with patch("azopenai.chat.validate_output"):
                result = chat_completion(
                    system_prompt="Extract CV data.",
                    user_prompt="John Doe, Python developer..."
                )

        assert isinstance(result, dict)

    def test_raises_on_invalid_json(self):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "this is not json"

        with patch("azopenai.chat.OpenAIClient") as MockClient:
            MockClient.return_value.call_responses.return_value = mock_response
            with pytest.raises(ValueError, match="not valid JSON"):
                chat_completion(
                    system_prompt="Extract CV data.",
                    user_prompt="Some content"
                )

    def test_calls_validate_output(self, sample_parsed_cv):
        mock_response = _make_mock_response({"results": [sample_parsed_cv]})

        with patch("azopenai.chat.OpenAIClient") as MockClient:
            MockClient.return_value.call_responses.return_value = mock_response
            with patch("azopenai.chat.validate_output") as mock_validate:
                chat_completion(
                    system_prompt="Extract CV data.",
                    user_prompt="Some content"
                )
                assert mock_validate.call_count == 1

    def test_passes_correct_messages(self, sample_parsed_cv):
        mock_response = _make_mock_response({"results": [sample_parsed_cv]})

        with patch("azopenai.chat.OpenAIClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.call_responses.return_value = mock_response
            with patch("azopenai.chat.validate_output"):
                chat_completion(
                    system_prompt="My system prompt",
                    user_prompt="My user prompt"
                )

            call_kwargs = mock_instance.call_responses.call_args[1]
            messages = call_kwargs["messages"]
            assert messages[0]["role"] == "system"
            assert messages[0]["content"] == "My system prompt"
            assert messages[1]["role"] == "user"
            assert messages[1]["content"] == "My user prompt"
