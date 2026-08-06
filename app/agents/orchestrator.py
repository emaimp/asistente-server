import base64
from typing import Any, Dict, List, Optional

from app.core import settings
from app.agents.files import _is_audio_name, _process_files
from app.services.session_service import new_session, get_session_messages, save_message
from app.services.stt_service import transcribe
from app.services.tts_service import generate as tts_generate
from app.services.llm_service import ask_question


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
