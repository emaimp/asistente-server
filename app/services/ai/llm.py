import re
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
        dtype="auto",
        device_map="auto",
    )

    _model_cache[model_id] = (processor, model)
    return processor, model

def ask_question(messages: list, model_id: str) -> dict:
    processor, model = _load_model(model_id)

    system_messages = [m for m in messages if m['role'] == 'system']
    if not system_messages:
        messages.insert(0, {"role": "system", "content": ""})

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]
    outputs = model.generate(**inputs, max_new_tokens=1024)
    response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)

    prompt = processor.decode(inputs["input_ids"][0], skip_special_tokens=False)
    result = processor.parse_response(response, prefix=prompt)

    if isinstance(result, dict):
        cleaned = str(result.get('text', result))
    else:
        cleaned = str(result)

    return {
        'raw': response,
        'cleaned': _clean_markdown(cleaned),
    }
