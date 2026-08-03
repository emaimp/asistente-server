from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app import routers

app = FastAPI(title="Ollama Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routers.llm_router, prefix="/api/llm", tags=["llm"])
