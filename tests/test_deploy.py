"""The Space image downloads the models by name; a renamed model must not silently re-download on every cold start."""

from pathlib import Path

from listright import cutout, embed, write_listing

ROOT = Path(__file__).resolve().parents[1]


def test_space_image_bakes_in_the_models_the_code_loads():
    dockerfile = (ROOT / "deploy/space.Dockerfile").read_text(encoding="utf-8")
    for model in (cutout.SAM_MODEL, embed.SIGLIP_MODEL, write_listing.WRITER_MODEL):
        assert f"'{model}'" in dockerfile


def test_space_server_does_not_trust_made_up_forwarded_headers():
    commands = [l for l in (ROOT / "deploy/start.sh").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    assert not any("forwarded-allow-ips" in l for l in commands)


def test_space_gets_a_torch_zerogpu_accepts():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from deploy_space import space_requirements

    reqs = space_requirements((ROOT / "requirements.txt").read_text(encoding="utf-8"))
    assert "torch==2.13.0" in reqs.splitlines() and "torchvision==0.28.0" in reqs.splitlines()
    assert "extra-index-url" not in reqs and "boto3==" in reqs


def test_space_does_not_start_gradios_node_server_on_our_port():
    # Spaces set GRADIO_SSR_MODE=true; its Node server would take port 7860 before uvicorn
    assert "ssr_mode=False" in (ROOT / "deploy/gradio/app.py").read_text(encoding="utf-8")
