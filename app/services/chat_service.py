import base64
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core import settings
from app.services.session_service import new_session, get_session_messages, save_message
from app.services.stt_service import transcribe
from app.services.tts_service import generate as tts_generate
from app.services.llm_service import ask_question
from app.services import file_service


def _is_audio_name(filename: str) -> bool:
    """Return True if the file name has an audio extension."""
    return Path(filename).suffix.lower() in file_service.AUDIO_EXTS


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


async def _process_files(
    files: List,
    user_instruction: str,
    model_id: str,
    vision_model_id: str,
) -> List[Dict[str, Any]]:
    """Analyze each file and return metadata + LLM suggestions. Does NOT modify files."""
    results = []
    tmp_dir = tempfile.mkdtemp(prefix="ai_service_")

    try:
        for upload_file in files:
            file_result = {
                "original_name": upload_file.filename,
                "status": "processed",
            }

            try:
                saved_path = await file_service.save_upload(upload_file, tmp_dir)
                file_type = file_service.detect_type(saved_path)
                info = file_service.get_file_info(saved_path)

                content = file_service.extract_content(saved_path)
                image_bytes = None

                if file_type == "image":
                    with open(saved_path, "rb") as f:
                        image_bytes = f.read()

                target_model = vision_model_id if file_type == "image" else model_id
                analysis = await _analyze_file(
                    user_instruction,
                    upload_file.filename,
                    file_type,
                    content,
                    image_bytes,
                    target_model,
                )

                file_result.update(
                    {
                        "file_type": file_type,
                        "mime_type": info["mime_type"],
                        "size_bytes": info["size_bytes"],
                        "analysis": analysis.get("analysis", ""),
                        "suggested_name": analysis.get("suggested_name"),
                        "suggested_folder": analysis.get("suggested_folder"),
                    }
                )

            except Exception as e:
                file_result["status"] = "error"
                file_result["error"] = str(e)

            results.append(file_result)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


async def process_query(
    files: Optional[List] = None,
    message: Optional[str] = None,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    stt_active: bool = False,
    tts_active: bool = False,
    language: Optional[str] = None,
    speaker: Optional[str] = None,
    instruct: Optional[str] = None,
) -> Dict[str, Any]:
    """Process a chat query acting as an agent: voice input (STT), file analysis, and voice output (TTS)."""

    if session_id:
        sid = int(session_id)
    else:
        sid = await new_session()

    model_id = model or settings.llm_model
    vision_model_id = settings.vision_model or model_id
    user_input = (message or "").strip()

    # STT: audio files become the spoken user message, not files to analyze.
    voice_inputs: List = []
    analyze_files: List = files or []
    if stt_active and analyze_files:
        voice_inputs = [f for f in analyze_files if _is_audio_name(f.filename or "")]
        analyze_files = [f for f in analyze_files if not _is_audio_name(f.filename or "")]

    if voice_inputs:
        transcripts = []
        for upload_file in voice_inputs:
            try:
                transcripts.append(await transcribe(upload_file))
            except Exception as e:
                transcripts.append(f"[error al transcribir: {e}]")
        voice_text = " ".join(t.strip() for t in transcripts if t.strip())
        if voice_text:
            user_input = f"{user_input}\n{voice_text}".strip()

    response = {"session_id": str(sid)}

    if analyze_files:
        file_results = await _process_files(analyze_files, user_input, model_id, vision_model_id)
        response["files_processed"] = file_results

        lines = []
        for r in file_results:
            if r["status"] == "error":
                lines.append(f"- {r['original_name']}: error ({r.get('error')})")
            else:
                analysis = r.get("analysis") or "Archivo procesado."
                lines.append(f"- {r['original_name']}: {analysis}")
        response["message"] = "Análisis completado.\n" + "\n".join(lines)

    else:
        if not user_input:
            raise ValueError("Missing 'message' or 'files'")

        await save_message(sid, "user", user_input)
        history = await get_session_messages(sid, settings.max_context_messages)
        result = await ask_question(history, model_id)
        raw_answer = result["raw"]
        cleaned_answer = result["cleaned"]
        await save_message(sid, "assistant", raw_answer)

        response["question"] = user_input
        response["raw_answer"] = raw_answer
        response["message"] = cleaned_answer

    if tts_active and "message" in response:
        audio_bytes = await tts_generate(response["message"], language, speaker, instruct)
        response["audio_data"] = base64.b64encode(audio_bytes).decode("utf-8")

    return response
