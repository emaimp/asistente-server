import os
import time
import uuid
from app.services.ollama import ask_question
from app.services.kokoro import generate_audio
from app.services.whisper import transcribe_audio
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

@router.post("/")
async def ask_from_audio(file: UploadFile = File(...)):
    try:
        # Transcribe el audio a texto
        text = await transcribe_audio(file)
        
        # Utiliza el texto transcrito como entrada para la pregunta
        answer = ask_question(text)
        print(f"Respuesta obtenida: {answer}")
        
        # Generar audio a partir de la respuesta
        audio_bytes = await generate_audio(answer, "ef_dora")
        
        # Guardar audio en archivo temporal
        filename = f"audio_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        filepath = os.path.join("app", "temp", filename)
        with open(filepath, "wb") as f:
            f.write(audio_bytes)
        
        return {"question": text, "answer": answer, "audio_url": f"/temp/{filename}", "audio_format": "wav"}
    except Exception as e:
        print(f"Excepción ocurrida: {e}")
        raise HTTPException(status_code=500, detail=str(e))
