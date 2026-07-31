from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from app.pipeline import process_query

router = APIRouter()

@router.post("/")
async def chat_endpoint(
    file: UploadFile = File(None),
    text: str = Form(None),
    session_id: str = Form(None),
    model: str = Form(None),
    language: str = Form(None),
    speaker: str = Form(None),
    instruct: str = Form(None)
):
    try:
        result = await process_query(
            file=file, text=text, session_id=session_id,
            model=model, language=language, speaker=speaker, instruct=instruct
        )
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=traceback.format_exc())
