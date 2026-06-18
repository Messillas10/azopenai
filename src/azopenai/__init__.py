"""
azopenai
--------
Azure OpenAI utility library for structured document processing.

Public API
----------
    from azopenai import profile_cvs
    from azopenai import chat_completion
    from azopenai import run_batch
"""

from azopenai.cv.profiling import profile_cvs
from azopenai.chat import chat_completion
from azopenai.batch import run_batch

__all__ = [
    "profile_cvs",
    "chat_completion",
    "run_batch",
]