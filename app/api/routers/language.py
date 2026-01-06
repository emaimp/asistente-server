from fastapi import APIRouter, Body

router = APIRouter()

# Variable global para almacenar el idioma activo
active_language: str = "a"

@router.post("/")
async def global_language(language: str = Body(..., embed=True)):
    global active_language
    active_language = language
    return {"message": "Idioma actualizado."}
