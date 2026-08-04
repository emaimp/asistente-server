import asyncio
import sqlite3
from pathlib import Path

DB_DIR = Path.home() / "Documents" / "asistente-server"
DB_PATH = DB_DIR / "conversations.db"

def _init_db():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id),
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id, created_at)
    """)
    conn.commit()
    conn.close()

def _create_session():
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.execute("INSERT INTO sessions DEFAULT VALUES")
    session_id = cur.lastrowid
    conn.commit()
    conn.close()
    return session_id

def _get_messages(session_id: int):
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY created_at",
        (session_id,),
    ).fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]

def _add_message(session_id: int, role: str, content: str):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
        (session_id, role, content),
    )
    conn.commit()
    conn.close()

async def init_db():
    await asyncio.to_thread(_init_db)

async def create_session() -> int:
    return await asyncio.to_thread(_create_session)

async def get_messages(session_id: int) -> list:
    return await asyncio.to_thread(_get_messages, session_id)

async def add_message(session_id: int, role: str, content: str):
    await asyncio.to_thread(_add_message, session_id, role, content)
