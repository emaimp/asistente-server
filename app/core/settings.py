import torch
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

_SERVICE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_SERVICE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # TTS
    tts_model: str = ""
    tts_device: str = ""
    tts_dtype: str = ""
    default_language: str = ""
    default_speaker: str = ""
    default_instruct: str = ""

    # STT
    whisper_model: str = ""

    # Ollama / LLM
    ollama_host: str = "http://localhost:11434"
    llm_model: str = ""
    vision_model: str = ""
    num_predict: int = 768
    num_ctx: int = 8192
    temperature: float = 0.7
    think: bool = False
    stream: bool = False
    system_prompt: str = ""
    llm_verbose: bool = False
    max_context_messages: int = 20

    @property
    def tts_torch_dtype(self):
        return getattr(torch, self.tts_dtype, torch.bfloat16)

settings = Settings()
