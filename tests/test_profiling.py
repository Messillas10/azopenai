"""
test_profiling.py
-----------------
Unit tests for azopenai.cv.profiling.profile_cvs
"""

import pytest
from unittest.mock import patch, MagicMock
from azopenai.cv.profiling import profile_cvs


class TestProfileCvsValidation:

    def test_raises_if_cvs_not_list(self, sample_system_prompt):
        with pytest.raises(ValueError, match="list"):
            profile_cvs("not a list", system_prompt=sample_system_prompt)

    def test_raises_if_cv_missing_content(self, sample_system_prompt):
        cvs = [{"document_id": "cv_001"}]  # missing 'content'
        with pytest.raises(ValueError, match="content"):
            profile_cvs(cvs, system_prompt=sample_system_prompt, mode="chat")

    def test_raises_if_cv_missing_content_batch(self, sample_system_prompt):
        cvs = [{"document_id": "cv_001"}]  # missing 'content'
        with pytest.raises(ValueError, match="content"):
            profile_cvs(cvs, system_prompt=sample_system_prompt, mode="batch")

    def test_empty_list_returns_empty(self, sample_system_prompt):
        with patch("azopenai.cv.profiling.run_batch", return_value=[]):
            result = profile_cvs([], system_prompt=sample_system_prompt, mode="batch")
            assert result == []


class TestProfileCvsChatMode:

    def test_chat_mode_calls_chat_completion(self, sample_cvs, sample_system_prompt, sample_parsed_cv):
        with patch("azopenai.cv.profiling.chat_completion", return_value=sample_parsed_cv) as mock_chat:
            results = profile_cvs(sample_cvs, system_prompt=sample_system_prompt, mode="chat")
            assert mock_chat.call_count == len(sample_cvs)
            assert len(results) == len(sample_cvs)

    def test_chat_mode_passes_correct_prompts(self, sample_cv, sample_system_prompt, sample_parsed_cv):
        with patch("azopenai.cv.profiling.chat_completion", return_value=sample_parsed_cv) as mock_chat:
            profile_cvs([sample_cv], system_prompt=sample_system_prompt, mode="chat")
            call_kwargs = mock_chat.call_args[1]
            assert call_kwargs["system_prompt"] == sample_system_prompt
            assert sample_cv["content"] in call_kwargs["user_prompt"]


class TestProfileCvsBatchMode:

    def test_batch_mode_calls_run_batch(self, sample_cvs, sample_system_prompt, sample_parsed_cv):
        with patch("azopenai.cv.profiling.run_batch", return_value=[sample_parsed_cv] * len(sample_cvs)) as mock_batch:
            results = profile_cvs(sample_cvs, system_prompt=sample_system_prompt, mode="batch")
            assert mock_batch.call_count == 1
            assert len(results) == len(sample_cvs)

    def test_batch_mode_uses_document_id_as_custom_id(self, sample_cvs, sample_system_prompt, sample_parsed_cv):
        with patch("azopenai.cv.profiling.run_batch", return_value=[sample_parsed_cv] * len(sample_cvs)) as mock_batch:
            profile_cvs(sample_cvs, system_prompt=sample_system_prompt, mode="batch")
            jobs = mock_batch.call_args[0][0]
            custom_ids = [j["custom_id"] for j in jobs]
            assert "cv_001" in custom_ids
            assert "cv_002" in custom_ids

    def test_batch_mode_is_default(self, sample_cvs, sample_system_prompt, sample_parsed_cv):
        with patch("azopenai.cv.profiling.run_batch", return_value=[sample_parsed_cv] * len(sample_cvs)) as mock_batch:
            profile_cvs(sample_cvs, system_prompt=sample_system_prompt)
            assert mock_batch.call_count == 1
