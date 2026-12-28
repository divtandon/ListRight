#!/bin/sh
# Starts the three processes that docker-compose.yml runs as separate services.
set -e
# Queue only: nothing to keep on disk (a restart loses queued jobs; the page shows an error and the seller retries)
redis-server --daemonize yes --dir /tmp --save "" --appendonly no
alembic upgrade head
# The worker restarts itself if it ever exits (a crashed job is retried from the processing list)
(while true; do python -m listright.worker || true; echo "worker exited; restarting in 2 s"; sleep 2; done) &
# No --forwarded-allow-ips="*": that would trust a made-up X-Forwarded-For. auth.client_ip reads the proxy's own entry.
exec uvicorn listright.api:app --host 0.0.0.0 --port 7860
