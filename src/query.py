import gc
import sys
import numpy as np
import ollama
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient

from config import QDRANT_URL, COLLECTION_NAME, EMBED_MODEL, GENERATION_MODEL, GENERATION_MODEL_LITE, TOP_K, RERANK_TOP_K, RERANKER_MODEL

MMR_LAMBDA = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity

def load_reranker():
    return CrossEncoder(RERANKER_MODEL)


def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def mmr(ranked, vectors, k, lmbda=MMR_LAMBDA):
    selected = []
    selected_vecs = []
    candidates = list(zip(ranked, vectors))

    while len(selected) < k and candidates:
        best_score = -float("inf")
        best_idx = 0
        for i, ((rel_score, result), vec) in enumerate(candidates):
            redundancy = max((cosine_sim(vec, sv) for sv in selected_vecs), default=0)
            mmr_score = lmbda * rel_score - (1 - lmbda) * redundancy
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i
        (_, result), vec = candidates.pop(best_idx)
        selected.append(result)
        selected_vecs.append(vec)

    return selected


def retrieve(client, question, reranker=None):
    query_vector = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=RERANK_TOP_K,
        with_vectors=True,
    ).points

    owns_reranker = reranker is None
    if owns_reranker:
        reranker = load_reranker()

    pairs = [(question, r.payload["text"]) for r in results]
    scores = reranker.predict(pairs)

    if owns_reranker:
        del reranker
        gc.collect()

    ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)

    seen_texts = set()
    deduped = []
    for s, r in ranked:
        text = r.payload["text"]
        if text not in seen_texts:
            seen_texts.add(text)
            deduped.append((s, r))

    ranked_vectors = [r.vector for _, r in deduped]
    selected = mmr(deduped, ranked_vectors, k=TOP_K)

    if len(selected) > 2:
        reordered = [selected[0]] + selected[2:] + [selected[1]]
    else:
        reordered = selected
    return reordered


MAX_CHUNK_WORDS = 120


SYSTEM_STRUCTURED = "You are a helpful assistant. Answer ONLY using the provided notes. Do not add any knowledge from outside the notes. Always reply in Russian. For each point you make, cite the note it came from in brackets. Stop as soon as the answer is complete. Do not repeat, summarize or continue after finishing."
SYSTEM_PROSE = "You are a helpful assistant. Write a coherent, flowing response using ONLY the provided notes. Do not add any knowledge from outside the notes. Preserve the tone, stance and voice of the notes exactly — do not soften, neutralize or reframe them. No bullet points. Cite the note in brackets when you use it. Stop as soon as the answer is complete. Do not repeat, summarize or continue after finishing."


def get_context_with_neighbors(client, result):
    source = result.payload["source"]
    idx = result.payload.get("chunk_index")
    if idx is None:
        return result.payload["text"]

    from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
    neighbor_indices = [i for i in [idx - 1, idx, idx + 1] if i >= 0]

    hits, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=[
            FieldCondition(key="source", match=MatchValue(value=source)),
            FieldCondition(key="chunk_index", range=Range(gte=neighbor_indices[0], lte=neighbor_indices[-1])),
        ]),
        limit=3,
        with_payload=True,
        with_vectors=False,
    )
    hits_sorted = sorted(hits, key=lambda h: h.payload["chunk_index"])
    return "\n\n".join(h.payload["text"] for h in hits_sorted)


def build_messages(question, results, prose=False, client=None, lite=False):
    context_parts = []
    word_limit = MAX_CHUNK_WORDS if lite else MAX_CHUNK_WORDS * 2
    for r in results:
        text = r.payload["text"] if lite else get_context_with_neighbors(client, r) if client else r.payload["text"]
        text = " ".join(text.split()[:word_limit])
        context_parts.append(f"[{r.payload['source']}]\n{text}")
    context = "\n\n---\n\n".join(context_parts)

    system = SYSTEM_PROSE if prose else SYSTEM_STRUCTURED
    end = "\n[END]" if lite else ""
    user = f"Notes:\n{context}\n\nQuestion: {question}\nAnswer in Russian (stop after answering, write [END] when done):{end}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ask(question, prose=False, think=False, lite=False):
    client = QdrantClient(url=QDRANT_URL)
    top_k = TOP_K
    results = retrieve(client, question)[:top_k]
    messages = build_messages(question, results, prose=prose, client=client, lite=lite)

    print("\nSources:")
    for r in results:
        preview = " ".join(r.payload["text"].split()[:20])
        print(f"  [{r.score:.2f}] {r.payload['source']}")
        print(f"         {preview}...")
    print()

    options = {
        "temperature": 0.3,
        "repeat_penalty": 1.8,
        "repeat_last_n": 512,
        "stop": ["Question:", "Notes:", "Вопрос:", "Заметки:", "[END]"],
    }
    if not lite:
        options.pop("repeat_penalty")
        options.pop("repeat_last_n")

    model = GENERATION_MODEL_LITE if lite else GENERATION_MODEL
    stream = ollama.chat(
        model=model,
        messages=messages,
        stream=True,
        think=think,
        options=options,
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
    parser.add_argument("--lite", action="store_true", help="reduced context for small models")
    parser.add_argument("--think", type=parse_bool, nargs="?", const=True, default=False)
    args = parser.parse_args()
    ask(" ".join(args.question), prose=args.prose, think=args.think, lite=args.lite)
