from . import model as model_router
from . import voice as voice_router
from . import language as language_router
from app.services.ask_service import ask_unified
from fastapi import APIRouter, UploadFile, File, HTTPException, Form

router = APIRouter()

@router.post("/")
async def ask_unified_endpoint(
    file: UploadFile = File(None),
    text: str = Form(None),
    session_id: str = Form(None)
    ):
    try:
        # Validar que al menos uno de file o text esté presente
        if not file and not text:
            raise HTTPException(status_code=400, detail="No se recibió 'file' (audio) o 'text'")

        # Llamar al servicio unificado con los routers activos
        result = await ask_unified(
            file=file,
            text=text,
            session_id=session_id,
            model=model_router.active_model,
            voice=voice_router.active_voice,
            language=language_router.active_language
        )
        return result

    except ValueError as e:
        # Manejar errores de validación del servicio
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"Excepción ocurrida: {e}")
        raise HTTPException(status_code=500, detail=str(e))
