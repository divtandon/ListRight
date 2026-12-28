"""Hugging Face Space entry point (Gradio SDK on free ZeroGPU hardware; Docker Spaces need PRO).

Starts what docker-compose.yml runs as separate services, then serves the ListRight API + page:
  Redis (job queue) -> database migrations (Neon) -> worker (models) -> FastAPI on port 7860.
The models run on the CPU in the worker process. ZeroGPU only lends a GPU to functions marked
@spaces.GPU in this process; gpu_available() is that one function, so the Space passes ZeroGPU's
startup check without spending the free GPU quota on every photo.
"""

import spaces  # noqa: F401  ZeroGPU wants this imported before anything imports torch

import os
import subprocess
import sys

# Not secrets. The secrets (DATABASE_URL, LISTRIGHT_JWT_SECRET, S3_ACCESS_KEY, S3_SECRET_KEY) are
# set in the Space's settings and arrive as environment variables.
for name, value in {
    "REDIS_URL": "redis://localhost:6379/0",
    "LISTRIGHT_BEHIND_PROXY": "1",
    "S3_ENDPOINT": "https://s3.us-east-2.amazonaws.com",
    "S3_REGION": "us-east-2",
    "S3_BUCKET": "listright-uploads-divtandon",
}.items():
    os.environ.setdefault(name, value)

# Queue only: nothing kept on disk (a restart loses queued jobs; the page shows an error and the seller retries)
subprocess.run(["redis-server", "--daemonize", "yes", "--dir", "/tmp", "--save", "", "--appendonly", "no"], check=True)
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)
# The worker restarts itself if it ever exits (a crashed job is retried from the processing list)
subprocess.Popen(["sh", "-c", f"while true; do {sys.executable} -m listright.worker || true; "
                              "echo 'worker exited; restarting in 2 s'; sleep 2; done"])


@spaces.GPU(duration=10)
def gpu_available() -> bool:
    import torch
    return torch.cuda.is_available()


import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from listright.api import app  # noqa: E402

with gr.Blocks(title="ListRight status") as status:
    gr.Markdown("ListRight runs at [/](/). This page only checks the Space's GPU.")
    gr.Button("Check GPU").click(gpu_available, outputs=gr.Textbox(label="GPU available"))

@app.middleware("http")
async def no_gradio_uploads(request, call_next):
    # The status page takes no files, but Gradio still serves an upload route anyone could fill the disk with
    if request.url.path.startswith("/gradio/") and "/upload" in request.url.path:
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse("not found", status_code=404)
    return await call_next(request)


# ssr_mode=False: Spaces set GRADIO_SSR_MODE=true, which starts a Node server that takes port 7860 first
app = gr.mount_gradio_app(app, status, path="/gradio", max_file_size="1kb", ssr_mode=False)
app.router.routes.insert(0, app.router.routes.pop())  # ahead of the page's catch-all "/" mount

if __name__ == "__main__":
    # No forwarded-allow-ips: auth.client_ip reads only the proxy's own X-Forwarded-For entry
    uvicorn.run(app, host="0.0.0.0", port=7860)
