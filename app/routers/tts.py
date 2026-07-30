import base64
from fastapi import APIRouter, Form, HTTPException
from app.core import settings
from app.services.ai.tts_qwen3 import generate_audio

router = APIRouter()

@router.post("/")
async def tts_endpoint(
    text: str = Form(...),
    language: str = Form(None),
    speaker: str = Form(None),
    instruct: str = Form(None),
):
    try:
        lang = language or settings.default_language
        spk = speaker or settings.default_speaker
        inst = instruct if instruct is not None else settings.default_instruct

        audio_bytes = await generate_audio(text, lang, spk, inst)
        audio_data = base64.b64encode(audio_bytes).decode("utf-8")

        return {
            "audio_data": audio_data,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
