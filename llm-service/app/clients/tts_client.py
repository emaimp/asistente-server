import base64
import httpx
from app.core import settings

async def generate_audio(text: str, language: str, speaker: str, instruct: str = "") -> bytes:
    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(
            f"{settings.tts_service_url}/api/tts/",
            data={
                "text": text,
                "language": language,
                "speaker": speaker,
                "instruct": instruct,
            },
        )
        response.raise_for_status()
        data = response.json()
        return base64.b64decode(data["audio_data"])
