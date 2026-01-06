import os
import time
import uuid
from pydantic import BaseModel
from . import model as model_router
from . import voice as voice_router
from . import language as language_router
from app.services.ask_service import ask_unified
from fastapi import APIRouter, HTTPException

class TTSRequest(BaseModel):
    text: str
    session_id: str = None

router = APIRouter()

@router.post("/")
async def generate(request: TTSRequest):
    try:
        # Llamar al servicio unificado solo con texto
        result = await ask_unified(
            file=None,
            text=request.text,
            session_id=request.session_id,
            model=model_router.active_model,
            voice=voice_router.active_voice,
            language=language_router.active_language
        )

        # Mantener la estructura de respuesta compatible con el endpoint original
        return {
            "input_text": request.text,
            "raw_answer": result["raw_answer"],
            "answer": result["answer"],
            "audio_url": result["audio_url"],
            "audio_format": result["audio_format"],
            "session_id": result["session_id"]
        }

    except Exception as e:
        print(f"Error en TTS: {e}")
        raise HTTPException(status_code=500, detail=str(e))
