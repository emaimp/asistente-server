from app.core import settings
from app.ai.qwen3 import generate_audio


async def generate(
    text: str,
    language: str | None = None,
    speaker: str | None = None,
    instruct: str | None = None,
) -> bytes:
    lang = language or settings.default_language
    spk = speaker or settings.default_speaker
    inst = instruct if instruct is not None else settings.default_instruct
    return await generate_audio(text, lang, spk, inst)
