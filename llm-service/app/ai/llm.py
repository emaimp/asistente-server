import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.core import settings

MAX_TOKENS = 768
MAX_CONTEXT_TOKENS = 4096

_model = None
_tokenizer = None

def _log(message: str) -> None:
    if settings.llm_verbose:
        print(f"[LLM] {message}")

def _clean_markdown(text: str) -> str:
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    text = re.sub(r"`{1,3}([^`]+)`{1,3}", r"\1", text)
    text = re.sub(r"```\w*", "", text)
    return text.strip()

def _truncate_messages(messages: list, tokenizer) -> list:
    total = 0
    truncated = []
    for msg in reversed(messages):
        tokens = tokenizer.encode(msg["content"])
        if total + len(tokens) > MAX_CONTEXT_TOKENS:
            break
        truncated.insert(0, msg)
        total += len(tokens)
    return truncated or messages[-1:]

def _load_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    _log(f"Model: {settings.llm_model}")
    _log("Loading tokenizer...")
    start = time.time()
    _tokenizer = AutoTokenizer.from_pretrained(settings.llm_model, trust_remote_code=True)
    _log(f"Tokenizer loaded in {time.time() - start:.2f}s")

    _log("Loading model (this may take a while)...")
    start = time.time()
    kwargs = {}
    if settings.llm_quant == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        kwargs["device_map"] = "auto"
        _log("4-bit quantization enabled")
    elif settings.llm_quant == "8bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = "auto"
        _log("8-bit quantization enabled")
    else:
        kwargs["device_map"] = "auto"

    _model = AutoModelForCausalLM.from_pretrained(
        settings.llm_model, trust_remote_code=True, **kwargs
    )
    _log(f"Model loaded in {time.time() - start:.2f}s")

    if torch.cuda.is_available():
        vram = torch.cuda.mem_get_info()
        _log(f"VRAM: {vram[1] / 2**30:.1f} GB total, {vram[0] / 2**30:.1f} GB free")
    return _model, _tokenizer

def ask_question(messages: list, model_id: str) -> dict:
    start = time.time()
    model, tokenizer = _load_model()

    if not any(m["role"] == "system" for m in messages) and settings.system_prompt:
        messages.insert(0, {"role": "system", "content": settings.system_prompt})

    messages = _truncate_messages(messages, tokenizer)

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        try:
            outputs = model.generate(**inputs, max_new_tokens=MAX_TOKENS)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError("CUDA out of memory. Reduce conversation context and try again.")
    response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

    try:
        result = tokenizer.parse_response(response, prefix=inputs["input_ids"])
        if isinstance(result, dict):
            cleaned = str(result.get("content", result))
        else:
            cleaned = str(result)
    except AttributeError:
        cleaned = response

    elapsed = time.time() - start
    new_tokens = len(outputs[0]) - input_len
    _log(
        f"▸ {settings.llm_model}: {elapsed:.2f}s | {new_tokens} tokens | "
        f"{new_tokens / max(elapsed, 1e-9):.1f} tok/s"
    )

    return {
        "raw": response,
        "cleaned": _clean_markdown(cleaned),
    }
