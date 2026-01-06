from fastapi import APIRouter, Body

router = APIRouter()

# Variable global para almacenar la voz activa
active_voice: str = "am_adam"

@router.post("/")
async def global_voice(voice: str = Body(..., embed=True)):
    global active_voice
    active_voice = voice
    return {"message": "Voz actualizada."}
