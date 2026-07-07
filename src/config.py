import os
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "notes"

EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "dmtx/qwen3.5-9b-abliterated")
GENERATION_MODEL_LITE = os.getenv("GENERATION_MODEL_LITE", "richardyoung/qwen3-4b-instruct-2507-abliterated")

CHUNK_SIZE = 200
CHUNK_OVERLAP = 50
TOP_K = 5
RERANK_TOP_K = 20
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
