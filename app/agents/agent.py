import json
import re
from typing import Optional

from app.agents.prompts import ANALYSIS_PROMPTS, FILE_ANALYSIS_PROMPT
from app.services.llm_service import ask_question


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
    system_prompt = ANALYSIS_PROMPTS.get(file_type, FILE_ANALYSIS_PROMPT)
    messages = [
        {"role": "system", "content": system_prompt},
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
