import sys
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import QDRANT_URL, EMBED_MODEL, GENERATION_MODEL, TOP_K, RERANK_TOP_K, RERANKER_MODEL

COLLECTION_NAME = "notes_lc"

SYSTEM = (
    "You are a helpful assistant. Answer ONLY using the provided notes. "
    "Do not add any knowledge from outside the notes. "
    "Always reply in Russian. "
    "For each point you make, cite the note it came from in brackets."
)


def build_chain():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )

    # MMR built into the retriever — replaces our hand-written mmr()
    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": RERANK_TOP_K, "fetch_k": RERANK_TOP_K * 2},
    )

    # reranker — replaces our CrossEncoder + sorting logic
    reranker = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    compressor = CrossEncoderReranker(model=reranker, top_n=TOP_K)
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    llm = ChatOllama(model=GENERATION_MODEL, temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        ("human", "Notes:\n{context}\n\nQuestion: {question}\nAnswer in Russian:"),
    ])

    def format_docs(docs):
        return "\n\n---\n\n".join(
            f"[{d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
        )

    # LCEL chain — replaces our build_messages() + ask() loop
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def ask(question):
    chain = build_chain()
    print()
    for chunk in chain.stream(question):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Question: ")
    ask(question)
