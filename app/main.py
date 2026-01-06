import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from app.core.cleanup import cleanup_temp_files
from app.api.routers import stt, tts, ask, status, model, voice, language

# Crear directorio para archivos temporales si no existe
os.makedirs("app/temp", exist_ok=True)

# Limpiar archivos temporales antiguos al iniciar la aplicación
cleanup_temp_files(max_age_hours=1)

app = FastAPI(title="AI Audio API")

# Configuración CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite todos los orígenes en desarrollo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(stt.router, prefix="/api/stt", tags=["speech-to-text"])
app.include_router(tts.router, prefix="/api/tts", tags=["text-to-speech"])
app.include_router(ask.router, prefix="/api/ask", tags=["ask-from-audio"])
app.include_router(model.router, prefix="/api/model", tags=["update-model"])
app.include_router(voice.router, prefix="/api/voice", tags=["update-voice"])
app.include_router(language.router, prefix="/api/language", tags=["update-language"])
app.include_router(status.router, prefix="/api/status", tags=["connection-status"])

# Servir archivos temporales de audio
app.mount("/temp", StaticFiles(directory="app/temp"), name="temp")
