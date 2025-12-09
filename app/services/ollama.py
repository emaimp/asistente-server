from ollama import chat
from ollama import ChatResponse

def ask_question(messages: list, model: str) -> str:
    print(f"\n🚀 Iniciando pregunta a LLM {model}.\n")

    # Agregar el prompt del sistema si no está presente
    system_messages = [msg for msg in messages if msg['role'] == 'system']
    if not system_messages:
        messages.insert(0, {
            'role': 'system',
            'content': "Responde siempre en español.",
        })

    response: ChatResponse = chat(model=model, messages=messages)
    # Limpiar la respuesta eliminando caracteres de formato markdown
    cleaned_response = response.message.content.translate(str.maketrans('', '', '**_`'))

    return cleaned_response
