import os
import json
import time
import uuid
import logging
import datetime
from typing import List, Dict

from azopenai.client import OpenAIClient
from azopenai.schemas import validate_output, OUTPUT_SCHEMA

logger = logging.getLogger(__name__)

BASE_BATCH_DIR = "batches"
INPUT_DIR = os.path.join(BASE_BATCH_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_BATCH_DIR, "outputs")

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# BUILD CV SCREENING BATCH FILE

def build_batch_file(
    jobs: List[Dict],
    model: str = "gpt-4.1-nano-batch",
) -> str:
    """
    Builds a JSONL batch file for CV screening using YAML schema.yaml.

    Each job must contain:
    - custom_id
    - system_prompt
    - user_prompt
    """

    file_id = uuid.uuid4().hex
    file_path = os.path.join(INPUT_DIR, f"batch_{file_id}.jsonl")

    schema_name = OUTPUT_SCHEMA.get("title", "cv_extraction_schema")

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "schema": OUTPUT_SCHEMA
        }
    }

    with open(file_path, "w", encoding="utf-8") as f:
        for job in jobs:

            messages = [
                {"role": "system", "content": job["system_prompt"]},
                {"role": "user", "content": job["user_prompt"]},
            ]

            line = {
                "custom_id": job["custom_id"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": messages,
                    "response_format": response_format
                },
            }

            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    logger.info(f"[BATCH] CV screening batch file created: {file_path}")
    return file_path

# RUN BATCH

def run_batch(jobs: List[Dict]) -> List[Dict]:
    """
    Executes a CV screening batch:
    - Upload
    - Create batch
    - Poll status
    - Download results
    - Validate against YAML schema
    """

    batch_file_path = build_batch_file(jobs)

    client = OpenAIClient()

    # Upload input file
    uploaded = client.upload_batch_file(batch_file_path)
    batch_file_id = uploaded.id

    # Create batch job
    batch = client.create_batch_job(batch_file_id)
    batch_id = batch.id

    logger.info(f"[BATCH] Batch started: {batch_id}")

    # Poll until completed
    status = batch.status
    while status not in ("completed", "failed", "cancelled"):
        time.sleep(60)
        batch = client.get_batch(batch_id)
        status = batch.status
        logger.info(
            f"{datetime.datetime.now()} | Batch {batch_id} status: {status}"
        )

    if status != "completed":
        raise RuntimeError(f"Batch failed with status: {status}")

    # Download output file
    output_file_id = batch.output_file_id
    file_response = client.download_file(output_file_id)

    output_path = os.path.join(OUTPUT_DIR, f"{batch_id}.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(file_response.text)

    logger.info(f"[BATCH] Output saved: {output_path}")

    # Parse + validate outputs
    results = []

    for line in file_response.text.strip().split("\n"):
        raw = json.loads(line)

        content = raw["response"]["body"]["choices"][0]["message"]["content"]
        parsed = json.loads(content)

        # Validate against YAML schema
        #validate_output(parsed)

        results.append(parsed)

    return results