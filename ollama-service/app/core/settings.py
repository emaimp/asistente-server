from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

_SERVICE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_SERVICE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_host: str = "http://localhost:11434"
    llm_model: str = ""
    num_predict: int = 768
    temperature: float = 0.7
    think: bool = False
    system_prompt: str = ""
    llm_verbose: bool = False
    max_context_messages: int = 20

settings = Settings()
