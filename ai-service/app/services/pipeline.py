import base64
import re
import sys
import time

from app.core import settings
from app.ai.ollama import generate


def _log(message: str) -> None:
    if settings.llm_verbose:
        text = f"[LLM] {message}"
        try:
            print(text)
        except UnicodeEncodeError:
            sys.stdout.buffer.write(text.encode("utf-8", errors="replace") + b"\n")


def _clean_markdown(text: str) -> str:
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    text = re.sub(r"`{1,3}([^`]+)`{1,3}", r"\1", text)
    text = re.sub(r"```\w*", "", text)
    return text.strip()


def _truncate_messages(messages: list) -> list:
    limit = max(settings.max_context_messages, 1)
    if len(messages) <= limit:
        return messages

    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"][-(limit - len(system)):]
    return system + rest


def _attach_images(messages: list, images: list) -> list:
    if not images or not messages:
        return messages

    encoded = [
        base64.b64encode(img).decode("utf-8") if isinstance(img, bytes) else img
        for img in images
    ]
    last = messages[-1]
    messages[-1] = {**last, "images": encoded}
    return messages


def _format_response(data: dict, default_model: str = "") -> dict:
    message = data.get("message", {})
    raw = message.get("content", "")
    return {
        "raw": raw,
        "cleaned": _clean_markdown(raw),
        "reasoning": message.get("reasoning"),
        "model": data.get("model", default_model),
        "eval_count": data.get("eval_count", 0),
        "eval_duration_s": round(data.get("eval_duration", 0) / 1e9, 3),
        "total_duration_s": round(data.get("total_duration", 0) / 1e9, 3),
    }


async def ask_question(
    messages: list,
    model_id: str = "",
    images: list | None = None,
    num_predict: int | None = None,
    think: bool | None = None,
) -> dict:
    messages = [dict(m) for m in messages]

    if not any(m["role"] == "system" for m in messages) and settings.system_prompt:
        messages.insert(0, {"role": "system", "content": settings.system_prompt})

    messages = _truncate_messages(messages)
    messages = _attach_images(messages, images)

    model = model_id or settings.llm_model
    start = time.time()
    data = await generate(messages, model=model, num_predict=num_predict, think=think)

    response = _format_response(data, default_model=model)

    elapsed = time.time() - start
    eval_rate = response["eval_count"] / max(response["eval_duration_s"], 1e-9)
    _log(
        f"▸ {response['model']}: total {elapsed:.2f}s | "
        f"{response['eval_count']} tokens @ {eval_rate:.1f} tok/s"
    )

    return response
