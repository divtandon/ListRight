"""Florence-2 (MIT, 0.23B, ~1 s on a laptop CPU) says in words what is in a photo.

Its item words (item_words) go to eBay's category suggestions: on 28 seller photos the right eBay
category came first for 17, against 10 when the whole sentence was sent (scripts/category_eval.py).
It sees shapes, not purpose: an X-wing lamp is "a model of a fighter jet on a stand", so the page
shows the caption for the seller to correct.
"""

import re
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


# Where a caption stops naming the item and starts describing the scene around it.
_SCENE = re.compile(r"\b(?:sitting|standing|lying|hanging|leaning|placed|mounted|attached|that|which|with|on|in|"
                    r"inside|next to|near|against|under|above|at|by|beside|in front of|is|are)\b")
_LEAD = re.compile(r"^(?:(?:a|an|the)\s+)?(?:(?:close up|closeup|picture|photo|image|view)\s+of\s+)?(?:(?:a|an|the)\s+)?")


def item_words(text: str) -> str:
    """A caption -> just the item's name, for eBay's category search.

    eBay's suggestions are a keyword search: "A bathroom scale sitting on a tiled floor next to a
    shower." gave Art Prints and Shower Curtains (the scene words won); "bathroom scale" gave
    Bathroom Scales. Falls back to the whole caption when nothing is left.
    """
    t = re.sub(r"\s+", " ", text.lower().strip(" .")).strip()
    t = _LEAD.sub("", t)
    cut = _SCENE.search(t)
    short = (t[:cut.start()] if cut else t).strip(" ,")
    return short or text
