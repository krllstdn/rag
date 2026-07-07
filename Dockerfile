FROM python:3.13-slim

WORKDIR /app

RUN pip install uv

COPY requirements.txt .
RUN uv pip install --system -r requirements.txt

COPY src/ ./src/

# pre-download reranker model into image so first query isn't slow
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-v2-m3')"

WORKDIR /app/src
CMD ["python", "api.py"]
