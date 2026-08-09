from typing import Any
from ollama import AsyncClient
from app.core import settings

_client: AsyncClient | None = None


def get_client() -> AsyncClient:
    """Return the shared AsyncClient, creating it lazily on first use."""
    global _client
    if _client is None:
        _client = AsyncClient(host=settings.ollama_host, timeout=600.0)
    return _client


async def close_client() -> None:
    """Close the shared AsyncClient (call on app shutdown)."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def chat(
    messages: list[dict],
    model: str = "",
    num_predict: int | None = None,
    think: bool | None = None,
    images: list | None = None,
) -> dict[str, Any]:
    model = model or settings.llm_model

    if images:
        messages = [dict(m) for m in messages]
        last = messages[-1]
        messages[-1] = {**last, "images": list(images)}

    options = {
        "num_predict": num_predict if num_predict is not None else settings.num_predict,
        "temperature": settings.temperature,
        "num_ctx": settings.num_ctx,
    }

    return await get_client().chat(
        model=model,
        messages=messages,
        stream=settings.stream,
        think=settings.think if think is None else think,
        options=options,
    )
