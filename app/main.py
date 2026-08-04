from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app import routers
from app.db import init_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_db()
        print("Application started successfully.")
        yield
    except Exception as e:
        print(f"Error during startup: {e}")
        yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routers.chat_router, prefix="/api/chat", tags=["chat"])
app.include_router(routers.tts_router, prefix="/api/tts", tags=["tts"])
app.include_router(routers.llm_router, prefix="/api/llm", tags=["llm"])
