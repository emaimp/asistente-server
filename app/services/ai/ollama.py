import re
from ollama import chat
from ollama import ChatResponse

def _clean_markdown(text: str) -> str:
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)
    text = re.sub(r'`{1,3}([^`]+)`{1,3}', r'\1', text)
    text = re.sub(r'```\w*', '', text)
    return text

def ask_question(messages: list, model: str) -> dict:
    system_messages = [msg for msg in messages if msg['role'] == 'system']
    if not system_messages:
        messages.insert(0, {
            'role': 'system',
            'content': "",
        })

    response: ChatResponse = chat(model=model, messages=messages)
    raw_response = response.message.content

    return {
        'raw': raw_response,
        'cleaned': _clean_markdown(raw_response)
    }
