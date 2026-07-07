import gc
import os
import json
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

import ollama
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from qdrant_client import QdrantClient

from config import QDRANT_URL, GENERATION_MODEL, GENERATION_MODEL_LITE
from query import retrieve, build_messages
from db import init_db, save_qa, get_history, delete_entry

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
_ollama_client = ollama.Client(host=OLLAMA_HOST)

STATIC_DIR = Path(__file__).parent / "static"


class State:
    qdrant: QdrantClient = None


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    state.qdrant = QdrantClient(url=QDRANT_URL)
    print("API ready.")
    yield
    state.qdrant.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    question: str
    prose: bool = False
    think: bool = False
    lite: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/history")
async def history():
    return await get_history()


@app.delete("/history/{entry_id}")
async def delete_history(entry_id: int):
    await delete_entry(entry_id)
    return {"status": "deleted"}


@app.post("/query")
async def query(req: QueryRequest):
    results = retrieve(state.qdrant, req.question)
    messages = build_messages(req.question, results, prose=req.prose, client=state.qdrant, lite=req.lite)

    sources = [
        {"source": r.payload["source"], "score": round(float(r.score), 3)}
        for r in results
    ]

    model = GENERATION_MODEL_LITE if req.lite else GENERATION_MODEL
    options = {"temperature": 0.3}
    if req.lite:
        options.update({"repeat_penalty": 1.8, "repeat_last_n": 512,
                        "stop": ["Question:", "Notes:", "Вопрос:", "Заметки:", "[END]"]})

    response = _ollama_client.chat(
        model=model,
        messages=messages,
        think=req.think,
        options=options,
    )
    answer = response.message.content
    await save_qa(req.question, answer, sources)
    return {"answer": answer, "sources": sources}


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    results = retrieve(state.qdrant, req.question)
    messages = build_messages(req.question, results, prose=req.prose, client=state.qdrant, lite=req.lite)

    sources = [
        {"source": r.payload["source"], "score": round(float(r.score), 3)}
        for r in results
    ]

    model = GENERATION_MODEL_LITE if req.lite else GENERATION_MODEL
    options = {"temperature": 0.3}
    if req.lite:
        options.update({"repeat_penalty": 1.8, "repeat_last_n": 512,
                        "stop": ["Question:", "Notes:", "Вопрос:", "Заметки:", "[END]"]})

    async def generate():
        yield f"data: {json.dumps({'sources': sources})}\n\n"
        stream = _ollama_client.chat(
            model=model,
            messages=messages,
            stream=True,
            think=req.think,
            options=options,
        )
        full_answer = []
        for chunk in stream:
            token = chunk.message.content
            if token:
                full_answer.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"
        await save_qa(req.question, "".join(full_answer), sources)

    return StreamingResponse(generate(), media_type="text/event-stream")


from fastapi.responses import FileResponse

@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
