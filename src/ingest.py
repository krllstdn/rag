import uuid
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import DATA_DIR, QDRANT_URL, COLLECTION_NAME, EMBED_MODEL


def load_documents():
    docs = []
    for path in DATA_DIR.glob("**/*.md"):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs


def chunk_text(text):
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 30]
    return paragraphs if paragraphs else [text.strip()]


def embed(text):
    response = ollama.embed(model=EMBED_MODEL, input=text)
    if not response.embeddings:
        return None
    return response.embeddings[0]


def setup_collection(client, vector_size):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ingest():
    client = QdrantClient(url=QDRANT_URL)
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    points = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        print(f"  {doc['source']}: {len(chunks)} chunks")
        for chunk in chunks:
            vector = embed(chunk)
            if vector is None:
                print(f"    skipped empty embedding: {repr(chunk[:60])}")
                continue
            if not points:
                setup_collection(client, len(vector))
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={"source": doc["source"], "text": chunk},
                )
            )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Stored {len(points)} chunks in Qdrant")


if __name__ == "__main__":
    ingest()
