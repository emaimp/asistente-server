from fastapi import APIRouter, Body

router = APIRouter()

# Variable global para almacenar el modelo activo de Ollama
active_model: str = "gemma3:4b"

@router.post("/")
async def global_model(model: str = Body(..., embed=True)):
    global active_model
    active_model = model
    return {"message": "Modelo actualizado."}
