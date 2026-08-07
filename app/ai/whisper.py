import os
import whisper
import tempfile
from app.core import settings

model = whisper.load_model(settings.whisper_model)

async def transcribe(file) -> str:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        audio_data = await file.read()
        tmp.write(audio_data)
        tmp.close()

        result = model.transcribe(tmp.name)

        os.unlink(tmp.name)
        return result["text"]
