import torch
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # All values below can be overridden via a .env file in the project root
    model_config = {"env_file": ".env", "extra": "ignore"}

    # LLM
    llm_model: str = ""
    llm_context_limit: int = "100"

    # STT
    whisper_model: str = "medium"

    # TTS
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    tts_device: str = "cuda:0"
    tts_dtype: str = "bfloat16"
    default_language: str = ""
    default_speaker: str = ""
    default_instruct: str = ""

    @property
    def tts_torch_dtype(self):
        return getattr(torch, self.tts_dtype, torch.bfloat16)

settings = Settings()
