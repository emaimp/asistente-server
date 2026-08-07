import io
import asyncio
import soundfile as sf
from app.core import settings
from qwen_tts import Qwen3TTSModel

_model = None

async def _get_model():
    global _model
    if _model is None:
        _model = Qwen3TTSModel.from_pretrained(
            settings.tts_model,
            device_map=settings.tts_device,
            dtype=settings.tts_torch_dtype,
        )
    return _model

async def generate_audio(
    text: str,
    language: str | None = None,
    speaker: str | None = None,
    instruct: str | None = None,
) -> bytes:
    lang = language or settings.default_language
    spk = speaker or settings.default_speaker
    inst = instruct if instruct is not None else settings.default_instruct
    model = await _get_model()
    loop = asyncio.get_event_loop()

    def _inference():
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=lang,
            speaker=spk,
            instruct=inst
        )
        audio_np = wavs[0]

        buffer_io = io.BytesIO()
        sf.write(buffer_io, audio_np, sr, format='WAV')
        buffer_io.seek(0)
        return buffer_io.read()

    return await loop.run_in_executor(None, _inference)
