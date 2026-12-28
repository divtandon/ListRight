"""Upload ListRight to its Hugging Face Space (Gradio SDK, free ZeroGPU hardware; see deploy/gradio/app.py).

    cd frontend && npm run build && cd ..     # the Space has no Node, so the built page is uploaded
    python scripts/deploy_space.py            # stage only: shows what would be uploaded
    python scripts/deploy_space.py --upload   # needs HF_TOKEN (write) in .env; the Space must exist

Docker Spaces need a paid plan since July 2026; deploy/space.Dockerfile is kept for any Docker host.

Only the files the image needs go up (no data/, tests, docs or secrets). The Space needs
these secrets in its settings: DATABASE_URL, LISTRIGHT_JWT_SECRET, S3_ACCESS_KEY, S3_SECRET_KEY.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SPACE = "divtandon/listright"
FOLDERS = ["listright", "allowed_values", "models", "migrations", "frontend/dist"]
# ZeroGPU accepts torch 2.8-2.13 only (its build said so on 27 Dec 2026), from the normal index (CUDA
# build); laptop and CI keep the CPU-only 2.16. The models still run on the Space's CPU.
SPACE_TORCH = {"torch": "2.13.0", "torchvision": "0.28.0"}
FILES = {"alembic.ini": "alembic.ini",
         "deploy/gradio/app.py": "app.py", "deploy/gradio/packages.txt": "packages.txt",
         "deploy/gradio/README.md": "README.md"}
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".env*")


def space_requirements(text: str) -> str:
    out = []
    for line in text.splitlines():
        name = line.split("==")[0].strip()
        if line.startswith("--extra-index-url"):
            continue  # the CPU-only index
        out.append(f"{name}=={SPACE_TORCH[name]}" if name in SPACE_TORCH else line)
    return "\n".join(out) + "\n"


def stage(to: Path) -> list[str]:
    assert (ROOT / "frontend/dist/index.html").exists(), "build the page first: cd frontend && npm run build"
    (to / "requirements.txt").write_text(space_requirements((ROOT / "requirements.txt").read_text(encoding="utf-8")),
                                         encoding="utf-8")
    for folder in FOLDERS:
        shutil.copytree(ROOT / folder, to / folder, ignore=SKIP)
    for src, dst in FILES.items():
        shutil.copy(ROOT / src, to / dst)
    files = sorted(str(p.relative_to(to)).replace("\\", "/") for p in to.rglob("*") if p.is_file())
    assert not any(Path(f).name.startswith(".env") for f in files), "a .env file was staged"
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        size = sum((Path(tmp) / f).stat().st_size for f in files)
        print(f"{len(files)} files, {size / 2**20:.1f} MB")
        if not args.upload:
            print("\n".join(files))
            return
        load_dotenv(ROOT / ".env")
        from huggingface_hub import HfApi
        HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
            folder_path=tmp, repo_id=SPACE, repo_type="space", commit_message="Deploy ListRight")
        print(f"uploaded; the Space is building: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
