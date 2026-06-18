from azopenai.batch import run_batch
from azopenai.chat import chat_completion
from azopenai.schemas import validate_output


def profile_cvs(
    cvs: list[dict],
    system_prompt: str,
    *,
    mode: str = "batch",
    model: str = "gpt-4.1-nano-batch",
    temperature: float = 0,
    poll_interval: int = 60,
) -> list[dict]:
    """
    Public API for CV Screening using Azure OpenAI.
    Supports batch or chat completion execution.
    """

    if not isinstance(cvs, list):
        raise ValueError("cvs must be a list of dictionaries.")

    # -------------------------
    # CHAT COMPLETION MODE
    # -------------------------

    if mode == "chat":

        results = []

        for i, cv in enumerate(cvs):

            if "content" not in cv:
                raise ValueError("Each CV must contain a 'content' field.")

            result = chat_completion(
                system_prompt=system_prompt,
                user_prompt=cv["content"]
            )

            results.append(result)

        return results

    # -------------------------
    # BATCH MODE
    # -------------------------

    jobs = []

    for i, cv in enumerate(cvs):
        if "content" not in cv:
            raise ValueError("Each CV must contain a 'content' field.")

        jobs.append({
            "custom_id": cv.get("document_id", f"cv_{i}"),
            "system_prompt": system_prompt,
            "user_prompt": cv["content"],
        })

    results = run_batch(jobs)

    return results