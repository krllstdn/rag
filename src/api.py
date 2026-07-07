import os
import json
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

import ollama
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient

from config import QDRANT_URL, GENERATION_MODEL, RERANKER_MODEL
from query import retrieve, build_messages

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
_ollama_client = ollama.Client(host=OLLAMA_HOST)


class State:
    qdrant: QdrantClient = None


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.qdrant = QdrantClient(url=QDRANT_URL)
    print("API ready.")
    yield
    state.qdrant.close()


app = FastAPI(lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    prose: bool = False
    think: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(req: QueryRequest):
    results = retrieve(state.qdrant, req.question)
    messages = build_messages(req.question, results, prose=req.prose, client=state.qdrant)

    sources = [
        {"source": r.payload["source"], "score": round(float(r.score), 3)}
        for r in results
    ]

    response = _ollama_client.chat(
        model=GENERATION_MODEL,
        messages=messages,
        think=req.think,
        options={"temperature": 0.3},
    )
    return {"answer": response.message.content, "sources": sources}


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    results = retrieve(state.qdrant, req.question)
    messages = build_messages(req.question, results, prose=req.prose, client=state.qdrant)

    sources = [
        {"source": r.payload["source"], "score": round(float(r.score), 3)}
        for r in results
    ]

    def generate():
        yield f"data: {json.dumps({'sources': sources})}\n\n"
        stream = _ollama_client.chat(
            model=GENERATION_MODEL,
            messages=messages,
            stream=True,
            think=req.think,
            options={"temperature": 0.3},
        )
        for chunk in stream:
            token = chunk.message.content
            if token:
                yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
