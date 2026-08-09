import re
import sys
import time
from app.core import settings
from app.ai.ollama import chat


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


def _ensure_system_prompt(messages: list) -> list:
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    if not system and settings.system_prompt:
        system = [{"role": "system", "content": settings.system_prompt}]
    return system + rest


def _format_response(data: dict, default_model: str = "") -> dict:
    message = data.get("message", {})
    raw = message.get("content", "")
    return {
        "raw": raw,
        "cleaned": _clean_markdown(raw),
        "thinking": message.get("thinking") or message.get("reasoning"),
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

    messages = _ensure_system_prompt(messages)

    model = model_id or settings.llm_model
    start = time.time()
    data = await chat(
        messages,
        model=model,
        num_predict=num_predict,
        think=think,
        images=images,
    )

    response = _format_response(data, default_model=model)

    elapsed = time.time() - start
    eval_rate = response["eval_count"] / max(response["eval_duration_s"], 1e-9)
    _log(
        f"▸ {response['model']}: total {elapsed:.2f}s | "
        f"{response['eval_count']} tokens @ {eval_rate:.1f} tok/s"
    )

    return response
