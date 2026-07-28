import torch
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # All values below can be overridden via a .env file in the project root
    # It is recommended to configure these values ​​using a virtual environment
    model_config = {"env_file": ".env", "extra": "ignore"}

    # LLM
    llm_model: str = ""
    llm_context_limit: int = 100

    # STT
    whisper_model: str = ""

    # TTS
    tts_model: str = ""
    tts_device: str = ""
    tts_dtype: str = ""
    default_language: str = ""
    default_speaker: str = ""
    default_instruct: str = ""

    @property
    def tts_torch_dtype(self):
        return getattr(torch, self.tts_dtype, torch.bfloat16)

settings = Settings()
