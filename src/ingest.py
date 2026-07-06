import uuid
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import DATA_DIR, QDRANT_URL, COLLECTION_NAME, EMBED_MODEL

BATCH_SIZE = 100


def load_documents():
    docs = []
    for path in DATA_DIR.glob("**/*.md"):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs


def chunk_text(text):
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 30]
    return paragraphs if paragraphs else [text.strip()]


def get_ingested_sources(client):
    sources = set()
    try:
        offset = None
        while True:
            results, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=250,
                offset=offset,
                with_payload=["source"],
                with_vectors=False,
            )
            for r in results:
                sources.add(r.payload["source"])
            if offset is None:
                break
    except Exception:
        pass
    return sources


def setup_collection(client, vector_size):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def upsert_batch(client, batch):
    client.upsert(collection_name=COLLECTION_NAME, points=batch)


def ingest():
    client = QdrantClient(url=QDRANT_URL)
    docs = load_documents()

    ingested = get_ingested_sources(client)
    remaining = [d for d in docs if d["source"] not in ingested]
    print(f"Loaded {len(docs)} documents — {len(ingested)} already ingested, {len(remaining)} to process")

    batch = []
    total = 0
    collection_ready = bool(ingested)

    for i, doc in enumerate(remaining, 1):
        chunks = chunk_text(doc["text"])
        if not chunks:
            continue

        print(f"  [{i}/{len(remaining)}] {doc['source']} ({len(chunks)} chunks)")
        response = ollama.embed(model=EMBED_MODEL, input=chunks)
        vectors = response.embeddings

        if not collection_ready:
            setup_collection(client, len(vectors[0]))
            collection_ready = True

        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if not vector:
                continue
            batch.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "source": doc["source"],
                        "text": chunk,
                        "chunk_index": idx,
                        "total_chunks": len(chunks),
                    },
                )
            )

        if len(batch) >= BATCH_SIZE:
            upsert_batch(client, batch)
            total += len(batch)
            batch = []
            print(f"  {total} chunks upserted...")

    if batch:
        upsert_batch(client, batch)
        total += len(batch)

    print(f"Done. Stored {total} new chunks in Qdrant")


if __name__ == "__main__":
    ingest()
