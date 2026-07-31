import re
import torch
from pathlib import Path
from transformers import AutoProcessor, AutoModelForMultimodalLM

_model_cache: dict = {}

def _clean_markdown(text: str) -> str:
    text = re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL)
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)
    text = re.sub(r'`{1,3}([^`]+)`{1,3}', r'\1', text)
    text = re.sub(r'```\w*', '', text)
    return text.strip()

def _load_model(model_id: str):
    if model_id in _model_cache:
        return _model_cache[model_id]

    cache_dir = Path.home() / "Documents" / "asistente-server" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        cache_dir=str(cache_dir),
        dtype=torch.bfloat16,
        device_map="cuda",
    )

    _model_cache[model_id] = (processor, model)
    return processor, model

def ask_question(messages: list, model_id: str) -> dict:
    processor, model = _load_model(model_id)

    system_messages = [m for m in messages if m['role'] == 'system']
    if not system_messages:
        messages.insert(0, {"role": "system", "content": ""})

    if processor.chat_template is None:
        processor.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}<|system|>\n{{ message['content'] }}\n"
            "{% elif message['role'] == 'user' %}<|user|>\n{{ message['content'] }}\n"
            "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}\n"
            "{% endif %}"
            "{% endfor %}<|assistant|>\n"
        )

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=512)
    response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)

    try:
        result = processor.parse_response(response, prefix=inputs["input_ids"])
        if isinstance(result, dict):
            cleaned = str(result.get('text', result))
        else:
            cleaned = str(result)
    except AttributeError:
        cleaned = response

    return {
        'raw': response,
        'cleaned': _clean_markdown(cleaned),
    }
