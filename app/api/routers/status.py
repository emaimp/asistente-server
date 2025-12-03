from datetime import datetime
from fastapi import APIRouter

router = APIRouter()

@router.get("/status")
async def status_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}
