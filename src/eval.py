import json
from query import retrieve
from qdrant_client import QdrantClient

from config import QDRANT_URL

EVAL_PATH = "eval.json"


def retrieve_sources(client, question):
    results = retrieve(client, question)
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
