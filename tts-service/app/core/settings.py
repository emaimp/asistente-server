import torch
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = {"env_file": ".env", "extra": "ignore"}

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
