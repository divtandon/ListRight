"""Florence-2 (MIT, 0.23B, ~1 s on a laptop CPU) says in words what is in a photo.

The words go to eBay's category suggestions: on 28 seller photos the right eBay category was in the
top 3 for 15 with the whole-photo caption and 17 with both captions (scripts/category_eval.py).
It sees shapes, not purpose: an X-wing lamp is "a model of a fighter jet on a stand", so the page
shows the caption for the seller to correct.
"""

from functools import cache

import torch

FLORENCE = "florence-community/Florence-2-base"


@cache
def _florence():
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    return Florence2ForConditionalGeneration.from_pretrained(FLORENCE).eval(), AutoProcessor.from_pretrained(FLORENCE)


@torch.inference_mode()
def caption(pil_image) -> str:
    """One short sentence, e.g. "A ceiling fan in a room with concrete walls."."""
    model, processor = _florence()
    inputs = processor(text="<CAPTION>", images=pil_image.convert("RGB"), return_tensors="pt")
    ids = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(text, task="<CAPTION>", image_size=pil_image.size)["<CAPTION>"].strip()
