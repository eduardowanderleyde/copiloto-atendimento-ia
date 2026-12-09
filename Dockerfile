FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src HF_HOME=/modelos FASTEMBED_CACHE_PATH=/modelos
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY ui ./ui
COPY avaliacao ./avaliacao

# Baixa o modelo de embeddings do Hugging Face no build (a API sobe sem internet)
RUN python -c "from copiloto.busca import modelo_embeddings; modelo_embeddings()"

RUN useradd -m -u 1000 app && chown -R app /app /modelos
USER app
EXPOSE 8000
CMD ["uvicorn", "copiloto.api:app", "--host", "0.0.0.0", "--port", "8000"]
