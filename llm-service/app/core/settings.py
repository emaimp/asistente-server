from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = {"env_file": ".env", "extra": "ignore"}

    llm_model: str = ""
    llm_context_limit: int = 100
    whisper_model: str = ""
    tts_service_url: str = "http://localhost:8001"
    default_language: str = "Spanish"
    default_speaker: str = ""
    default_instruct: str = ""
    system_prompt: str = ""
    llm_verbose: bool = False
    llm_quant: str = "none"

settings = Settings()
