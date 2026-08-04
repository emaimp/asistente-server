from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from typing import Optional
from app.services import ask_question

router = APIRouter()

class LLMRequest(BaseModel):
    messages: list[dict] = Field(
        ...,
        examples=[[{"role": "user", "content": "¿Qué es Ollama?"}]],
    )
    model: Optional[str] = None
    num_predict: Optional[int] = None
    think: Optional[bool] = None
    images: Optional[list[str]] = None

class TextRequest(BaseModel):
    content: str = Field(..., examples=["¿Qué es Ollama?"])
    model: Optional[str] = None
    num_predict: Optional[int] = None
    think: Optional[bool] = None

async def _call(
    messages: list,
    model: Optional[str] = None,
    images: list | None = None,
    num_predict: Optional[int] = None,
    think: Optional[bool] = None,
) -> dict:
    try:
        return await ask_question(messages, model, images, num_predict, think)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/")
async def llm_endpoint(req: LLMRequest):
    return await _call(req.messages, req.model, req.images, req.num_predict, req.think)

@router.post("/text")
async def llm_text(req: TextRequest):
    return await _call(
        [{"role": "user", "content": req.content}],
        req.model,
        num_predict=req.num_predict,
        think=req.think,
    )

@router.post("/upload")
async def llm_upload(
    content: str = Form(...),
    image: Optional[UploadFile] = File(None),
    model: Optional[str] = Form(None),
    num_predict: Optional[int] = Form(None),
    think: Optional[bool] = Form(None),
):
    images = [await image.read()] if image is not None else None
    return await _call(
        [{"role": "user", "content": content}],
        model,
        images=images,
        num_predict=num_predict,
        think=think,
    )
