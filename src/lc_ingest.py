from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import DATA_DIR, QDRANT_URL, EMBED_MODEL

COLLECTION_NAME = "notes_lc"


def ingest():
    # load
    loader = DirectoryLoader(str(DATA_DIR), glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"}, show_progress=True)
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")

    # chunk — paragraph-aware, same logic as raw version
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " "],
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    # embed + store — LangChain handles collection creation, batching, upserting
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL)

    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        force_recreate=True,
    )
    print(f"Stored {len(chunks)} chunks in Qdrant collection '{COLLECTION_NAME}'")


if __name__ == "__main__":
    ingest()
