from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from typing import List, Optional
from app.agents import process_query

router = APIRouter()


@router.post("/")
async def chat_endpoint(
    files: Optional[List[UploadFile]] = File(None),
    message: Optional[str] = Form(None),
    stt: Optional[UploadFile] = File(None),
    session_id: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    tts: bool = Form(False),
    language: Optional[str] = Form(None),
    speaker: Optional[str] = Form(None),
    instruct: Optional[str] = Form(None),
):
    try:
        return await process_query(
            files=files,
            message=message,
            stt=stt,
            session_id=session_id,
            model=model,
            tts=tts,
            language=language,
            speaker=speaker,
            instruct=instruct,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
