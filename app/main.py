from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.db import init_db
from app.ai.ollama import close_client
from app.routers import tts_router, llm_router, chat_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    print("AI Service started.")
    yield
    await close_client()

app = FastAPI(title="AI Service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tts_router, prefix="/api/tts", tags=["tts"])
app.include_router(llm_router, prefix="/api/llm", tags=["llm"])
app.include_router(chat_router, prefix="/api/chat", tags=["chat"])
