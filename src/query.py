import sys
import ollama
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient

from config import QDRANT_URL, COLLECTION_NAME, EMBED_MODEL, GENERATION_MODEL, TOP_K, RERANK_TOP_K, RERANKER_MODEL

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def retrieve(client, question):
    vector = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=RERANK_TOP_K,
    ).points

    reranker = get_reranker()
    pairs = [(question, r.payload["text"]) for r in results]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
    return [r for _, r in ranked[:TOP_K]]


MAX_CHUNK_WORDS = 120


SYSTEM_STRUCTURED = "You are a helpful assistant. Answer ONLY using the provided notes. Do not add any knowledge from outside the notes. Always reply in Russian. For each point you make, cite the note it came from in brackets."
SYSTEM_PROSE = "You are a helpful assistant. Write a coherent, flowing response using ONLY the provided notes. Do not add any knowledge from outside the notes. Preserve the tone, stance and voice of the notes exactly — do not soften, neutralize or reframe them. No bullet points. Cite the note in brackets when you use it."


def build_messages(question, results, prose=False):
    context_parts = []
    for r in results:
        text = " ".join(r.payload["text"].split()[:MAX_CHUNK_WORDS])
        context_parts.append(f"[{r.payload['source']}]\n{text}")
    context = "\n\n---\n\n".join(context_parts)

    system = SYSTEM_PROSE if prose else SYSTEM_STRUCTURED
    user = f"Notes:\n{context}\n\nQuestion: {question}\nAnswer in Russian:"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ask(question, prose=False, think=False):
    client = QdrantClient(url=QDRANT_URL)
    results = retrieve(client, question)
    messages = build_messages(question, results, prose=prose)

    print("\nSources:")
    for r in results:
        preview = " ".join(r.payload["text"].split()[:20])
        print(f"  [{r.score:.2f}] {r.payload['source']}")
        print(f"         {preview}...")
    print()

    stream = ollama.chat(
        model=GENERATION_MODEL,
        messages=messages,
        stream=True,
        think=think,
        options={"temperature": 0.3},
    )
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print()


if __name__ == "__main__":
    import argparse

    def parse_bool(v):
        return v.lower() not in ("false", "0", "no")

    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--prose", action="store_true")
    parser.add_argument("--think", type=parse_bool, nargs="?", const=True, default=False)
    args = parser.parse_args()
    ask(" ".join(args.question), prose=args.prose, think=args.think)
