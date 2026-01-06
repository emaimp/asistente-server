from app.services.ai.whisper import transcribe_audio
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

@router.post("/")
async def transcribe(file: UploadFile = File(...)):
    try:
        text = await transcribe_audio(file)
        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

