import base64
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any, List

from app.core import settings
from app.services.session_service import new_session, get_session_messages, save_message
from app.services.stt_service import transcribe
from app.services.tts_service import generate as tts_generate
from app.services.llm_service import ask_question
from app.services import file_service


FILE_ACTION_PROMPT = """You are a file management assistant. When the user asks you to rename, move, describe, or answer questions about files, analyze the file content and determine the best action.

Available actions:
- rename: Change the file name based on its content
- move: Move the file to a destination folder
- rename+move: Rename and move the file
- describe: Generate a description of the file content (for images, describe what you see; for documents, summarize)
- answer: Answer a specific question about the file content
- none: No action needed

Respond ONLY with a JSON object (no markdown, no explanation):
{
  "action": "rename" | "move" | "rename+move" | "describe" | "answer" | "none",
  "new_name": "suggested_name.ext" (only for rename actions),
  "dest_folder": "folder/path" (only for move actions),
  "answer": "description or answer text" (only for describe/answer actions),
  "reason": "Brief explanation of why this name/action was chosen"
}

Rules for new_name:
- Keep the original file extension
- Use descriptive names based on content
- Use snake_case or keep spaces as needed
- Example: if PDF is about "quarterly sales report 2024", name it "quarterly_sales_report_2024.pdf"
"""


async def _analyze_file(file_path: str, content: str, user_instruction: str, model_id: str) -> dict:
    """Ask the LLM to analyze a file and determine the best action."""
    messages = [
        {"role": "system", "content": FILE_ACTION_PROMPT},
        {"role": "user", "content": f"User instruction: {user_instruction}\n\nFile content:\n{content[:3000]}"},
    ]

    try:
        result = await ask_question(messages, model_id)
        raw = result["raw"]
        json_match = _extract_json(raw)
        if json_match:
            return json_match
    except Exception:
        pass

    return {"action": "none", "reason": "Could not determine action"}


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


async def _process_files(
    files: List,
    user_instruction: str,
    model_id: str,
    dest_folder: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Process each file: extract content, analyze with LLM, execute action."""
    results = []
    tmp_dir = tempfile.mkdtemp(prefix="ai_service_")

    try:
        for upload_file in files:
            file_result = {
                "original_name": upload_file.filename,
                "status": "processed",
                "path": None,
                "action_taken": None,
            }

            try:
                saved_path = await file_service.save_upload(upload_file, tmp_dir)
                content = file_service.extract_content(saved_path)

                analysis = await _analyze_file(saved_path, content, user_instruction, model_id)

                action = analysis.get("action", "none")
                current_path = saved_path

                if action in ("rename", "rename+move"):
                    new_name = analysis.get("new_name")
                    if new_name:
                        current_path = file_service.rename_file(saved_path, new_name)
                        file_result["original_name"] = Path(saved_path).name
                        file_result["path"] = current_path
                        file_result["action_taken"] = f"renamed to {new_name}"

                if action in ("move", "rename+move"):
                    target = dest_folder or analysis.get("dest_folder")
                    if target:
                        current_path = file_service.move_file(current_path, target)
                        file_result["path"] = current_path
                        if file_result["action_taken"]:
                            file_result["action_taken"] += f" + moved to {target}"
                        else:
                            file_result["action_taken"] = f"moved to {target}"

                if action in ("describe", "answer"):
                    file_result["answer"] = analysis.get("answer", "")
                    file_result["action_taken"] = action

                if action == "none":
                    file_result["status"] = "skipped"
                    file_result["action_taken"] = analysis.get("reason", "No action needed")
                    file_result["path"] = saved_path

            except Exception as e:
                file_result["status"] = "error"
                file_result["action_taken"] = str(e)

            results.append(file_result)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


async def process_query(
    files: Optional[List] = None,
    dest_folder: Optional[str] = None,
    text: Optional[str] = None,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    stt_active: bool = False,
    tts_active: bool = False,
    return_audio: bool = False,
    language: Optional[str] = None,
    speaker: Optional[str] = None,
    instruct: Optional[str] = None,
) -> Dict[str, Any]:
    """Process a chat query with optional file processing."""

    if return_audio and not tts_active:
        raise ValueError("Audio requested but TTS is not active (tts_active=false)")

    if session_id:
        sid = int(session_id)
    else:
        sid = await new_session()

    model_id = model or settings.llm_model

    if text:
        user_input = text
    else:
        raise ValueError("Missing 'text' or 'files'")

    response = {
        "session_id": str(sid),
    }

    if files and len(files) > 0:
        file_results = await _process_files(files, user_input, model_id, dest_folder)
        response["files_processed"] = file_results
        processed_names = [f"{r['original_name']} -> {r.get('action_taken', '?')}" for r in file_results]
        summary = f"Processed {len(file_results)} files:\n" + "\n".join(f"- {n}" for n in processed_names)
        response["answer"] = summary
    else:
        await save_message(sid, "user", user_input)
        history = await get_session_messages(sid, settings.max_context_messages)
        result = await ask_question(history, model_id)
        raw_answer = result["raw"]
        cleaned_answer = result["cleaned"]
        await save_message(sid, "assistant", raw_answer)
        response["question"] = user_input
        response["raw_answer"] = raw_answer
        response["answer"] = cleaned_answer

    if return_audio and "answer" in response:
        audio_bytes = await tts_generate(response["answer"], language, speaker, instruct)
        response["audio_data"] = base64.b64encode(audio_bytes).decode("utf-8")

    return response
