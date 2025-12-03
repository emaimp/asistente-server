import os
import time
import uuid
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException
from app.services.kokoro import generate_audio

class TTSRequest(BaseModel):
    text: str
    voice: str = "ef_dora"

class TTSResponse(BaseModel):
    audio_url: str
    audio_format: str

router = APIRouter()

@router.post("/", response_model=TTSResponse)
async def generate(request: TTSRequest):
    try:
        audio_bytes = await generate_audio(request.text, request.voice)

        # Guardar audio en archivo temporal
        filename = f"tts_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        filepath = os.path.join("app", "temp", filename)
        with open(filepath, "wb") as f:
            f.write(audio_bytes)

        return TTSResponse(audio_url=f"/temp/{filename}", audio_format="wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
