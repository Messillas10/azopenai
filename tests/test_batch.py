"""
test_batch.py
-------------
Unit tests for azopenai.batch
"""

import os
import json
import pytest
from unittest.mock import patch, MagicMock, mock_open
from azopenai.batch import build_batch_file, run_batch


class TestBuildBatchFile:

    def test_creates_jsonl_file(self, tmp_path, sample_system_prompt):
        jobs = [
            {
                "custom_id": "cv_001",
                "system_prompt": sample_system_prompt,
                "user_prompt": "Some CV content here",
            }
        ]

        with patch("azopenai.batch.INPUT_DIR", str(tmp_path)):
            filepath = build_batch_file(jobs)

        assert os.path.exists(filepath)
        assert filepath.endswith(".jsonl")

    def test_jsonl_has_correct_number_of_lines(self, tmp_path, sample_system_prompt):
        jobs = [
            {"custom_id": f"cv_{i:03d}", "system_prompt": sample_system_prompt, "user_prompt": f"CV content {i}"}
            for i in range(5)
        ]

        with patch("azopenai.batch.INPUT_DIR", str(tmp_path)):
            filepath = build_batch_file(jobs)

        with open(filepath, encoding="utf-8") as f:
            lines = [l for l in f.readlines() if l.strip()]

        assert len(lines) == 5

    def test_each_line_is_valid_json(self, tmp_path, sample_system_prompt):
        jobs = [
            {"custom_id": "cv_001", "system_prompt": sample_system_prompt, "user_prompt": "CV content"}
        ]

        with patch("azopenai.batch.INPUT_DIR", str(tmp_path)):
            filepath = build_batch_file(jobs)

        with open(filepath, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    parsed = json.loads(line)
                    assert "custom_id" in parsed
                    assert "body" in parsed

    def test_custom_id_preserved(self, tmp_path, sample_system_prompt):
        jobs = [
            {"custom_id": "my_custom_id", "system_prompt": sample_system_prompt, "user_prompt": "content"}
        ]

        with patch("azopenai.batch.INPUT_DIR", str(tmp_path)):
            filepath = build_batch_file(jobs)

        with open(filepath, encoding="utf-8") as f:
            line = json.loads(f.readline())

        assert line["custom_id"] == "my_custom_id"


class TestRunBatch:

    def _mock_batch_response(self, custom_id="cv_001"):
        content = json.dumps({
            "results": [{
                "document_id": custom_id,
                "document_type": "CV",
                "work_experience": [],
                "educational_level": [],
                "certificates": [],
                "soft_skills": [],
                "hard_skills": ["Python"],
                "languages": [],
            }]
        })
        line = json.dumps({
            "custom_id": custom_id,
            "response": {
                "body": {
                    "choices": [{"message": {"content": content}}]
                }
            }
        })
        return line

    def test_run_batch_returns_list(self, tmp_path, sample_system_prompt):
        jobs = [{"custom_id": "cv_001", "system_prompt": sample_system_prompt, "user_prompt": "content"}]

        mock_client = MagicMock()
        mock_client.upload_batch_file.return_value = MagicMock(id="file_123")
        mock_client.create_batch_job.return_value = MagicMock(id="batch_123", status="completed", output_file_id="out_123")
        mock_client.get_batch.return_value = MagicMock(status="completed", output_file_id="out_123")

        mock_file_response = MagicMock()
        mock_file_response.text = self._mock_batch_response("cv_001")
        mock_client.download_file.return_value = mock_file_response

        with patch("azopenai.batch.INPUT_DIR", str(tmp_path)):
            with patch("azopenai.batch.OUTPUT_DIR", str(tmp_path)):
                with patch("azopenai.batch.OpenAIClient", return_value=mock_client):
                    results = run_batch(jobs)

        assert isinstance(results, list)
        assert len(results) == 1
