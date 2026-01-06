from ollama import chat
from ollama import ChatResponse

def ask_question(messages: list, model: str) -> dict:
    print(f"\n🚀 Iniciando pregunta a LLM {model}.\n")

    # Agregar el prompt del sistema si no está presente
    system_messages = [msg for msg in messages if msg['role'] == 'system']
    if not system_messages:
        messages.insert(0, {
            'role': 'system',
            'content': "",
        })

    # Realizar la llamada al modelo
    response: ChatResponse = chat(model=model, messages=messages)
    # Obtener la respuesta cruda
    raw_response = response.message.content
    # Limpiar la respuesta eliminando caracteres de formato markdown
    cleaned_response = raw_response.translate(str.maketrans('', '', '**_`'))

    return {
        'raw': raw_response,
        'cleaned': cleaned_response
    }
