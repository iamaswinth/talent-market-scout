FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
ENV PORT=8000
# One worker: paused runs live in this process's MemorySaver.
CMD ["sh", "-c", "uv run --no-dev uvicorn scout.web:app --host 0.0.0.0 --port ${PORT}"]
