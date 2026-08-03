from app.ai.whisper import transcribe_audio


async def transcribe(file) -> str:
    return await transcribe_audio(file)
