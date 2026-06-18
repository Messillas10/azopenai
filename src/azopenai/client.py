# client.py

import os
import backoff
import logging
from dotenv import load_dotenv
from openai import AzureOpenAI, RateLimitError, InternalServerError


# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Soporta tanto los nombres originales (AZOPENAI_APIKEY / AZURE_OPENAI_ENDPOINT)
# como los nombres del proyecto poc-agentrrhh (OPENAI_API_KEY / OPENAI_ENDPOINT)
AZ_OPENAI_KEY          = os.getenv("AZOPENAI_APIKEY")        or os.getenv("OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT  = os.getenv("AZURE_OPENAI_ENDPOINT")  or os.getenv("OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT") or os.getenv("OPENAI_DEPLOYMENT_NAME")

API_VERSION = "2024-12-01-preview"


class OpenAIClient:
    """
    Minimal Azure OpenAI client wrapper using Chat Completions API.
    No backoff, no schemas, solo que funcione estable.
    """

    def __init__(self):
        if not AZ_OPENAI_KEY or not AZURE_OPENAI_ENDPOINT:
            raise ValueError("Missing AZOPENAI_APIKEY or AZURE_OPENAI_ENDPOINT in .env")

        self.deployment = AZURE_OPENAI_DEPLOYMENT
        self.client = AzureOpenAI(
            api_key=AZ_OPENAI_KEY,
            api_version=API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
        )

    # CHAT COMPLETIONS WITH BACKOFF

    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=6,
        max_time=60,
        jitter=backoff.full_jitter,
        on_backoff=lambda details: logger.warning(
            f"[BACKOFF] intento #{details['tries']} — {details['exception']} — esperando {details['wait']:.2f}s"
        ),
        on_giveup=lambda details: logger.error(
            f"[ERROR] Retries agotados — último error: {details['exception']}"
        )
    )

    def call_responses(self, **kwargs):
        try:
            logger.info("Calling Azure OpenAI...")

            if 'max_output' in kwargs:
                kwargs['max_tokens'] = kwargs.pop('max_output')
            if 'max_output_tokens' in kwargs:
                kwargs['max_tokens'] = kwargs.pop('max_output_tokens')

            if 'model' not in kwargs:
                kwargs['model'] = self.deployment
                
            return self.client.chat.completions.create(**kwargs)
        except RateLimitError:
            # Error de rate limit
            logger.warning("[RATE LIMIT] Detectado error 429.")
            raise
        except InternalServerError:
            # Error del servidor
            logger.warning("[SERVER ERROR] Detectado error 500 de Azure.")
            raise
        except Exception as e:
            # Culaquier otro error
            logger.error(f"[GENERAL ERROR] Ocurrió un error: {e}")
            raise

    def get_client(self):
        return self.client

    # BATCH

    def upload_batch_file(self, file_path: str):
        logger.info(f"Uploading batch input file: {file_path}")
        return self.client.files.create(
            file=open(file_path, "rb"),
            purpose="batch",
        )

    def create_batch_job(self, input_file_id: str):
        logger.info("Creating batch job...")
        return self.client.batches.create(
            input_file_id=input_file_id,
            endpoint="/chat/completions",
            completion_window="24h",
        )

    def get_batch(self, batch_id: str):
        return self.client.batches.retrieve(batch_id)

    def download_file(self, file_id: str):
        return self.client.files.content(file_id)

