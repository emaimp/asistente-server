import asyncio
from fastapi import APIRouter, Form, HTTPException
from app.core import settings
from app.db import create_session, get_messages, add_message
from app.services.ai.llm import ask_question

router = APIRouter()

@router.post("/")
async def llm_endpoint(
    text: str = Form(...),
    session_id: str = Form(None),
    model: str = Form(None),
):
    try:
        if session_id:
            sid = int(session_id)
        else:
            sid = await create_session()

        model_id = model or settings.llm_model

        await add_message(sid, "user", text)

        history = await get_messages(sid)
        history = history[-settings.llm_context_limit:]

        result = await asyncio.to_thread(ask_question, history, model_id)
        raw_answer = result["raw"]
        cleaned_answer = result["cleaned"]

        await add_message(sid, "assistant", raw_answer)

        return {
            "raw_answer": raw_answer,
            "cleaned_answer": cleaned_answer,
            "session_id": str(sid),
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
