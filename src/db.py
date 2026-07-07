import aiosqlite
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "history.db"


async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        await db.commit()


async def save_qa(question: str, answer: str, sources: list):
    import json
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO history (question, answer, sources) VALUES (?, ?, ?)",
            (question, answer, json.dumps(sources)),
        )
        await db.commit()


async def get_history(limit: int = 50):
    import json
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT id, question, answer, sources, created_at FROM history ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "sources": json.loads(r["sources"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]


async def delete_entry(entry_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM history WHERE id = ?", (entry_id,))
        await db.commit()
