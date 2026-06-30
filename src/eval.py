import json
import ollama
from qdrant_client import QdrantClient

from config import QDRANT_URL, COLLECTION_NAME, EMBED_MODEL, TOP_K

EVAL_PATH = "eval.json"


def retrieve_sources(client, question):
    vector = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=TOP_K,
    ).points
    return [r.payload["source"] for r in results]


def run_eval():
    client = QdrantClient(url=QDRANT_URL)
    cases = json.loads(open(EVAL_PATH).read())

    hits = 0
    misses = []

    for case in cases:
        question = case["question"]
        expected = set(case["expected_sources"])
        retrieved = retrieve_sources(client, question)

        if expected & set(retrieved):
            hits += 1
        else:
            misses.append({"question": question, "expected": list(expected), "got": retrieved})

    total = len(cases)
    print(f"\nHit rate: {hits}/{total} = {hits/total:.0%}\n")

    if misses:
        print("Misses:")
        for m in misses:
            print(f"  Q: {m['question']}")
            print(f"     expected: {m['expected']}")
            print(f"     got:      {m['got']}")
            print()


if __name__ == "__main__":
    run_eval()
