import base64
from fastapi import UploadFile
from typing import Optional, Dict, Any
from app.core import settings
from app.db import create_session, get_messages, add_message
from app.ai import ask_question, transcribe_audio
from app.clients.tts_client import generate_audio

async def process_query(
    file: Optional[UploadFile] = None,
    text: Optional[str] = None,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    language: Optional[str] = None,
    speaker: Optional[str] = None,
    instruct: Optional[str] = None
) -> Dict[str, Any]:

    try:
        if not file and not text:
            raise ValueError("Missing 'file' (audio) or 'text'")

        if session_id:
            session_id = int(session_id)
        else:
            session_id = await create_session()

        model = model or settings.llm_model
        language = language or settings.default_language
        speaker = speaker or settings.default_speaker
        instruct = instruct or settings.default_instruct

        if text:
            user_input = text
        else:
            user_input = await transcribe_audio(file)

        await add_message(session_id, "user", user_input)

        history = await get_messages(session_id)
        history = history[-settings.llm_context_limit:]

        result = ask_question(history, model)
        raw_answer = result['raw']
        cleaned_answer = result['cleaned']

        await add_message(session_id, "assistant", raw_answer)

        audio_bytes = await generate_audio(cleaned_answer, language, speaker, instruct)
        audio_data = base64.b64encode(audio_bytes).decode("utf-8")

        return {
            "question": user_input,
            "raw_answer": raw_answer,
            "answer": cleaned_answer,
            "audio_data": audio_data,
            "session_id": str(session_id)
        }

    except Exception as e:
        raise
