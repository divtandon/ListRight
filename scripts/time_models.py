"""Time each ListRight model on this CPU. Usage: python scripts/time_models.py <image.jpg> [model-key ...]"""
import gc, statistics, sys, time
import torch
from PIL import Image

torch.manual_seed(0)
img = Image.open(sys.argv[1]).convert("RGB")
only = set(sys.argv[2:])

def timed(fn, runs):
    fn()  # warm-up run, not counted
    t = []
    for _ in range(runs):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return statistics.median(t)

def params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6

def report(name, load_s, run_s, m, what):
    print(f"{name:<34} load {load_s:5.1f}s | {what}: {run_s:6.2f}s | {params(m):6.0f}M params", flush=True)

@torch.inference_mode()
def sam():
    from transformers import Sam2Model, Sam2Processor
    s = time.perf_counter()
    m = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny").eval()
    p = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
    load = time.perf_counter() - s
    w, h = img.size
    inp = p(images=img, input_points=[[[[w // 2, h // 2]]]], input_labels=[[[1]]], return_tensors="pt")
    report("SAM 2.1 tiny", load, timed(lambda: m(**inp), 5), m, "1 tap -> 3 masks")

@torch.inference_mode()
def siglip():
    from transformers import AutoModel, AutoProcessor
    s = time.perf_counter()
    m = AutoModel.from_pretrained("google/siglip2-base-patch16-224").eval()
    p = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")
    load = time.perf_counter() - s
    labels = [f"a photo of a {c} chair" for c in
              ["black", "white", "gray", "brown", "beige", "blue", "red", "green", "yellow", "pink"]] * 5  # 50 values
    ii = p(images=img, return_tensors="pt")
    ti = p(text=labels, padding="max_length", max_length=64, return_tensors="pt")
    report("SigLIP 2 base", load, timed(lambda: m.get_image_features(**ii), 5), m, "1 image embedding")
    report("SigLIP 2 base", 0, timed(lambda: m.get_text_features(**ti), 3), m, "50 label embeddings")

PROMPT = ('Write a JSON object {"title": ..., "description": ...} for an eBay listing. '
          'Use ONLY these facts: type=chair, color=Gray, material=Fabric, style=Mid-Century. '
          'Title at most 80 characters. Description 2 sentences.')

@torch.inference_mode()
def llm(repo):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    s = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).eval()
    load = time.perf_counter() - s
    msgs = [{"role": "user", "content": PROMPT}]
    try:  # Qwen3.x: turn off the "thinking" preamble
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    out = {}
    def gen():
        out["ids"] = m.generate(**ids, max_new_tokens=120, do_sample=False)
    t = timed(gen, 1)
    n = out["ids"].shape[1] - ids["input_ids"].shape[1]
    report(repo.split("/")[1], load, t, m, f"{n} tokens ({n / t:.1f} tok/s)")
    print("    sample:", tok.decode(out["ids"][0][ids["input_ids"].shape[1]:], skip_special_tokens=True)[:200].replace("\n", " "), flush=True)

jobs = {"sam": sam, "siglip": siglip,
        "qwen2.5-1.5b": lambda: llm("Qwen/Qwen2.5-1.5B-Instruct"),
        "qwen3.5-0.8b": lambda: llm("Qwen/Qwen3.5-0.8B"),
        "qwen3.5-2b": lambda: llm("Qwen/Qwen3.5-2B")}
print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, image {img.size}")
for k, fn in jobs.items():
    if only and k not in only:
        continue
    try:
        fn()
    except Exception as e:
        print(f"{k:<34} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
    gc.collect()
