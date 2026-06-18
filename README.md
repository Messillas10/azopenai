# azopenai

Python library for structured document processing using Azure OpenAI. Provides a simple interface for CV screening, chat completions, and batch processing via the Azure OpenAI API.

---

## Features

- **CV Screening** — extract structured data from CVs using GPT-4.1-nano, in batch or chat mode
- **Batch API** — process large volumes of documents asynchronously using Azure OpenAI Batch
- **Chat Completions** — single document processing with schema validation
- **Schema validation** — JSON schema enforcement on all model outputs

---

## Installation

```bash
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in the root of your project:

```env
AZOPENAI_APIKEY=your_azure_openai_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.cognitiveservices.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4.1-nano
```

---

## Quick Start

### CV Screening — Batch mode (recommended for large volumes)

```python
from azopenai import profile_cvs

SYSTEM_PROMPT = """
You are an expert HR analyst. Extract structured information from the CV provided.
Return only valid JSON following the schema.
"""

cvs = [
    {"document_id": "cv_001", "content": "John Doe\nSenior Python Developer..."},
    {"document_id": "cv_002", "content": "Jane Smith\nData Engineer..."},
]

results = profile_cvs(cvs, system_prompt=SYSTEM_PROMPT, mode="batch")
```

### CV Screening — Chat mode (for small volumes or testing)

```python
results = profile_cvs(cvs, system_prompt=SYSTEM_PROMPT, mode="chat")
```

### Single document — Chat completion

```python
from azopenai import chat_completion

result = chat_completion(
    system_prompt="Extract structured data from this document.",
    user_prompt="John Doe, Senior Developer, 5 years experience..."
)
```

### Raw batch — Custom jobs

```python
from azopenai import run_batch

jobs = [
    {
        "custom_id": "doc_001",
        "system_prompt": "Analyse this text.",
        "user_prompt": "Some document content here.",
    }
]

results = run_batch(jobs)
```

---

## Project Structure

```
azopenai/
├── src/
│   └── azopenai/
│       ├── __init__.py          # Public API
│       ├── api.py               # Entry point alias
│       ├── client.py            # Azure OpenAI client wrapper
│       ├── batch.py             # Batch API logic
│       ├── chat.py              # Chat completions
│       ├── schemas.py           # Output schema validation
│       ├── schema.yml           # JSON schema definition
│       └── cv/
│           └── profiling.py     # profile_cvs() implementation
├── examples/                    # Usage examples
├── notebooks/                   # Interactive demos
├── tests/                       # Unit tests
├── setup.py
├── requirements.txt
└── README.md
```

---

## Output Schema

The library validates all model outputs against the JSON schema defined in `schema.yml`. The schema enforces structured extraction of:

- Work experience (role, company, timeframe, responsibilities)
- Education (degree, university, discipline)
- Hard and soft skills
- Languages with proficiency levels
- Certificates and courses

---

## Extending the Library

To use a custom schema, modify `src/azopenai/schema.yml` or pass a custom system prompt that instructs the model to follow your desired output format.

To add a new document type (e.g. cover letters, job descriptions), create a new module under `src/azopenai/` following the same pattern as `cv/profiling.py`.

---

## Requirements

- Python 3.11+
- Azure OpenAI resource with GPT-4.1-nano deployment
- Azure OpenAI Batch API enabled on your resource

---

## License

MIT
