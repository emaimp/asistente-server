from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import tts_router, llm_router

app = FastAPI(title="AI Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tts_router, prefix="/api/tts", tags=["tts"])
app.include_router(llm_router, prefix="/api/llm", tags=["llm"])
