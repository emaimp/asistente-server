from ollama import chat
from ollama import ChatResponse

def ask_question(text: str) -> str:
    print("\n🚀 Iniciando pregunta a LLM.\n")
    
    response: ChatResponse = chat(model='gemma3:4b', messages=[
      {
        'role': 'system',
        'content': "Responde siempre en español.",
      },
      {
        'role': 'user',
        'content': text,
      },
    ])
    # Limpiar la respuesta eliminando caracteres de formato markdown
    cleaned_response = response.message.content.translate(str.maketrans('', '', '**_`'))
    
    return cleaned_response
