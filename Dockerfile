# The whole ListRight app in one container: the web page (built by Node) served by the
# FastAPI server, which runs the models on CPU. Postgres + pgvector runs next to it (compose).
#
#   docker compose up -d --build        then open http://localhost:8000
#
# Stage 1 builds the page; only its output (static files) is copied into stage 2,
# so Node and node_modules never ship.
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# Empty API address = same origin: the page calls /analyze on the server that served it.
ENV VITE_API_URL=""
RUN npm run build

FROM python:3.13-slim
# libgl/libglib: OpenCV needs them even without a screen.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY listright/ listright/
COPY allowed_values/ allowed_values/
COPY models/ models/
COPY migrations/ migrations/
COPY alembic.ini .
COPY --from=web /web/dist frontend/dist

# Model weights (~3 GB) download on first use into HF_HOME; compose mounts a cache there.
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface
# Run as a normal user, not root.
RUN useradd --create-home app && mkdir -p /cache/huggingface && chown -R app /cache /app
USER app
EXPOSE 8000
# Create/upgrade the tables, then serve. The catalog is loaded once with scripts/load_catalog_db.py.
CMD ["sh", "-c", "alembic upgrade head && uvicorn listright.api:app --host 0.0.0.0 --port 8000"]
