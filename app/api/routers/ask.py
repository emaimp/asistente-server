import os
import time
import uuid
from . import model as model_router
from . import voice as voice_router
from . import language as language_router
from app.services.ollama import ask_question
from app.services.kokoro import generate_audio
from app.services.whisper import transcribe_audio
from fastapi import APIRouter, UploadFile, File, HTTPException, Form

router = APIRouter()

# Almacenamiento en memoria para historial de conversaciones
conversation_history = {}

@router.post("/")
async def ask_from_audio(
    file: UploadFile = File(...),
    session_id: str = Form(None)
    ):
    try:
        # Generar session_id si no se proporciona
        if not session_id:
            session_id = str(uuid.uuid4())

        # Transcribe el audio a texto
        text = await transcribe_audio(file)

        # Obtener o inicializar el historial de la conversación
        if session_id not in conversation_history:
            conversation_history[session_id] = []

        # Agregar el mensaje del usuario al historial
        conversation_history[session_id].append({
            'role': 'user',
            'content': text,
        })

        # Limitar el historial a los últimos 20 mensajes para no exceder el contexto
        if len(conversation_history[session_id]) > 20:
            conversation_history[session_id] = conversation_history[session_id][-20:]

        # Utiliza el historial completo para la pregunta y el modelo global
        result = ask_question(conversation_history[session_id], model_router.active_model)
        raw_answer = result['raw']
        cleaned_answer = result['cleaned']
        print(f"Respuesta (cruda): {raw_answer}")
        print(f"Respuesta (limpia): {cleaned_answer}")

        # Agregar la respuesta del asistente al historial (usando la limpia)
        conversation_history[session_id].append({
            'role': 'assistant',
            'content': cleaned_answer,
        })

        # Generar audio a partir de la respuesta limpia
        audio_bytes = await generate_audio(cleaned_answer, voice_router.active_voice, language_router.active_language)

        # Guardar audio en archivo temporal
        filename = f"audio_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        filepath = os.path.join("app", "temp", filename)
        with open(filepath, "wb") as f:
            f.write(audio_bytes)
        return {
            "question": text,
            "raw_answer": raw_answer,
            "answer": cleaned_answer,
            "audio_url": f"/temp/{filename}",
            "audio_format": "wav",
            "session_id": session_id
            }

    except Exception as e:
        print(f"Excepción ocurrida: {e}")
        raise HTTPException(status_code=500, detail=str(e))
