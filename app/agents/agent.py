import json
import re
from typing import Optional

from app.services.llm_service import ask_question


AGENT_PROMPT = """You are an assistant that analyzes files (images, documents, text, audio transcriptions) and returns structured JSON so the client app can present the analysis and apply suggested file changes locally (rename/move on the user's device).

For each file you receive its name, type, and either:
- the extracted text content (for documents/text files),
- an image attached to the message (for images),
- a transcription (for audio files).

Respond ONLY with a JSON object (no markdown, no code fences, no explanation):
{
  "analysis": "Content analysis in the same language as the user. For images describe what you see; for documents/text summarize the main content; answer the user's instruction about this file.",
  "suggested_name": "descriptive_name.ext" or null,
  "suggested_folder": "folder name" or null
}

Rules for suggested_name:
- Keep the original file extension exactly.
- Use a descriptive name based on the content, aligned with the user's request.
- Example: a PDF about "quarterly sales report 2024" -> "quarterly_sales_report_2024.pdf".
- If the user did not ask to rename and there is no clearly better name, return null.

Rules for suggested_folder:
- Return a folder name only if the user asked to move the file or a natural category is evident (e.g. "fotos", "documentos", "facturas"). Otherwise return null."""


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON from the LLM response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


async def _analyze_file(
    user_instruction: str,
    file_name: str,
    file_type: str,
    content: str,
    image_bytes: Optional[bytes],
    model_id: str,
) -> dict:
    """Ask the LLM to analyze a single file and return structured JSON."""
    user_prompt = (
        f"User instruction: {user_instruction or '(no instruction — just analyze and suggest)'}\n\n"
        f"File name: {file_name}\nFile type: {file_type}\n\n"
        f"File content:\n{content[:4000]}"
    )
    messages = [
        {"role": "system", "content": AGENT_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        result = await ask_question(
            messages,
            model_id,
            images=[image_bytes] if image_bytes else None,
        )
        parsed = _extract_json(result["raw"])
        if parsed:
            return parsed
    except Exception:
        pass

    return {}
