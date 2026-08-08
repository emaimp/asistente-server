import httpx
from app.core import settings

async def generate(
    messages: list,
    model: str = "",
    num_predict: int | None = None,
    think: bool | None = None,
) -> dict:
    model = model or settings.llm_model

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": settings.think if think is None else think,
        "options": {
            "num_predict": num_predict if num_predict is not None else settings.num_predict,
            "temperature": settings.temperature,
            "num_ctx": settings.num_ctx,
        },
    }

    async with httpx.AsyncClient(timeout=600.0) as client:
        response = await client.post(f"{settings.ollama_host}/api/chat", json=payload)
        if response.status_code != 200:
            raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")
        return response.json()
