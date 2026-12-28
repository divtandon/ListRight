# ListRight on a free Hugging Face Space (CPU basic: 2 vCPU, 16 GB RAM).
# One container runs what docker-compose.yml runs as separate services: Redis (job queue),
# the worker (models) and the API + page. Postgres is Neon; photos go to AWS S3.
# scripts/deploy_space.py uploads this file as the Space's Dockerfile.
FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ENV VITE_API_URL=""
RUN npm run build

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 redis-server \
    && rm -rf /var/lib/apt/lists/*
# Spaces run the container as uid 1000
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The three models (~3 GB) go into the image, so a cold start doesn't fetch them again. Before the
# code is copied, so a code change doesn't download them again. Same ids as cutout.py, embed.py, write_listing.py.
ENV PYTHONUNBUFFERED=1 HF_HOME=/home/user/.cache/huggingface
USER user
RUN python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('facebook/sam2.1-hiera-tiny', 'google/siglip2-base-patch16-224', 'Qwen/Qwen3.5-0.8B')]"
USER root

COPY --chown=user listright/ listright/
COPY --chown=user allowed_values/ allowed_values/
COPY --chown=user models/ models/
COPY --chown=user migrations/ migrations/
COPY --chown=user alembic.ini start.sh ./
COPY --chown=user --from=web /web/dist frontend/dist

USER user

# Not secrets. The secrets (DATABASE_URL, LISTRIGHT_JWT_SECRET, S3_ACCESS_KEY, S3_SECRET_KEY)
# are set in the Space's settings and arrive as environment variables.
ENV REDIS_URL=redis://localhost:6379/0 LISTRIGHT_BEHIND_PROXY=1 \
    S3_ENDPOINT=https://s3.us-east-2.amazonaws.com S3_REGION=us-east-2 S3_BUCKET=listright-uploads-divtandon
EXPOSE 7860
CMD ["sh", "start.sh"]
