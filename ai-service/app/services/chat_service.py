import base64
from typing import Optional, Dict, Any
from app.core import settings
from app.services.session_service import new_session, get_session_messages, save_message
from app.services.stt_service import transcribe
from app.services.tts_service import generate as tts_generate
from app.services.llm_service import ask_question


async def process_query(
    file=None,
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

    if file and not stt_active:
        raise ValueError("Audio received but STT is not active (stt_active=false)")

    if return_audio and not tts_active:
        raise ValueError("Audio requested but TTS is not active (tts_active=false)")

    if session_id:
        sid = int(session_id)
    else:
        sid = await new_session()

    model_id = model or settings.llm_model

    if file:
        user_input = await transcribe(file)
    elif text:
        user_input = text
    else:
        raise ValueError("Missing 'file' (audio) or 'text'")

    await save_message(sid, "user", user_input)

    history = await get_session_messages(sid, settings.max_context_messages)
    result = await ask_question(history, model_id)
    raw_answer = result["raw"]
    cleaned_answer = result["cleaned"]

    await save_message(sid, "assistant", raw_answer)

    response = {
        "question": user_input,
        "raw_answer": raw_answer,
        "answer": cleaned_answer,
        "session_id": str(sid),
    }

    if return_audio:
        audio_bytes = await tts_generate(cleaned_answer, language, speaker, instruct)
        response["audio_data"] = base64.b64encode(audio_bytes).decode("utf-8")

    return response
