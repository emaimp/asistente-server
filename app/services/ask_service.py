import os
import time
import uuid
from fastapi import UploadFile
from typing import Optional, Dict, Any

# Importar los servicios AI
from .ai.ollama import ask_question
from .ai.kokoro import generate_audio
from .ai.whisper import transcribe_audio

# Almacenamiento en memoria para historial de conversaciones
conversation_history: Dict[str, list] = {}

async def ask_unified(
    file: Optional[UploadFile] = None,
    text: Optional[str] = None,
    session_id: Optional[str] = None,
    model: str = None,
    voice: str = None,
    language: str = None
) -> Dict[str, Any]:
    """
    Servicio unificado para procesar preguntas por audio o texto
    Args:
        file: Archivo de audio opcional
        text: Texto directo opcional
        session_id: ID de sesión para historial
        model: Modelo LLM a usar (requerido)
        voice: Voz para síntesis (requerido)
        language: Idioma para síntesis (requerido)
    Returns:
        Dict con question, raw_answer, answer, audio_url, session_id
    """
    try:
        # Validar que al menos uno de file o text esté presente
        if not file and not text:
            raise ValueError("No se recibió 'file' (audio) o 'text'")

        # Generar session_id si no se proporciona
        if not session_id:
            session_id = str(uuid.uuid4())

        # Priorizar text si está presente, sino transcribir audio
        if text:
            user_input = text
            print(f"Procesando entrada de texto: {user_input}")
        else:
            # Transcribe el audio a texto
            user_input = await transcribe_audio(file)
            print(f"Procesando entrada de audio transcrita: {user_input}")

        # Obtener o inicializar el historial de la conversación
        if session_id not in conversation_history:
            conversation_history[session_id] = []

        # Agregar el mensaje del usuario al historial
        conversation_history[session_id].append({
            'role': 'user',
            'content': user_input,
        })

        # Limitar el historial a los últimos 20 mensajes para no exceder el contexto
        if len(conversation_history[session_id]) > 20:
            conversation_history[session_id] = conversation_history[session_id][-20:]

        # Utiliza el historial completo para la pregunta y el modelo
        result = ask_question(conversation_history[session_id], model)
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
        audio_bytes = await generate_audio(cleaned_answer, voice, language)

        # Guardar audio en archivo temporal
        filename = f"audio_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        filepath = os.path.join("app", "temp", filename)
        with open(filepath, "wb") as f:
            f.write(audio_bytes)

        return {
            "question": user_input,
            "raw_answer": raw_answer,
            "answer": cleaned_answer,
            "audio_url": f"/temp/{filename}",
            "audio_format": "wav",
            "session_id": session_id
        }

    except Exception as e:
        print(f"Excepción ocurrida: {e}")
        raise
