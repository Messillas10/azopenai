# chat.py

import json
from azopenai.client import OpenAIClient
from azopenai.schemas import validate_output, OUTPUT_SCHEMA


def chat_completion(system_prompt: str, user_prompt: str) -> dict:
    """Runs a ChatCompletion with schema validation for input and output."""

    client = OpenAIClient()
    
    schema_name = OUTPUT_SCHEMA.get("title", "cv_extraction_schema")

    response = client.call_responses(
        model="gpt-4.1-nano",
        max_output=10000,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": OUTPUT_SCHEMA,
            },
        },
    )

    raw_text = response.choices[0].message.content

    # Convert to JSON
    try:
        output_json = json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(
            f"Model output is not valid JSON.\nRaw output:\n{raw_text}"
        )

    # Validate output JSON
    validate_output(output_json)

    return output_json