from app.db import init_db, create_session, get_messages, add_message


async def get_session_messages(session_id: int, limit: int = 20) -> list:
    messages = await get_messages(session_id)
    return messages[-limit:]


async def new_session() -> int:
    return await create_session()


async def save_message(session_id: int, role: str, content: str) -> None:
    await add_message(session_id, role, content)
