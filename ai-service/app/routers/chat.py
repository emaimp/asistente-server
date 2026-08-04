from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from typing import List, Optional
from app.services.chat_service import process_query

router = APIRouter()


@router.post("/")
async def chat_endpoint(
    files: Optional[List[UploadFile]] = File(None),
    file: Optional[UploadFile] = File(None),
    dest_folder: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    stt_active: bool = Form(False),
    tts_active: bool = Form(False),
    return_audio: bool = Form(False),
    language: Optional[str] = Form(None),
    speaker: Optional[str] = Form(None),
    instruct: Optional[str] = Form(None),
):
    try:
        all_files = []
        if files:
            all_files.extend(files)
        if file:
            all_files.append(file)

        return await process_query(
            files=all_files if all_files else None,
            dest_folder=dest_folder,
            text=text,
            session_id=session_id,
            model=model,
            stt_active=stt_active,
            tts_active=tts_active,
            return_audio=return_audio,
            language=language,
            speaker=speaker,
            instruct=instruct,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
