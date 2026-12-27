FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY app ./app
COPY data/chroma ./data/chroma
RUN mkdir -p data/pdfs && chown -R user:user /app

USER user
ENV FASTEMBED_CACHE_PATH=/app/.cache HOME=/home/user
RUN /app/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

EXPOSE 7860
CMD ["/app/.venv/bin/streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]