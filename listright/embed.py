"""SigLIP 2 image and text vectors, shared by pick_details and retrieve.

Vectors are L2-normalized, so cosine similarity is just a dot product.
"""

from functools import cache

import numpy as np
import torch

SIGLIP_MODEL = "google/siglip2-base-patch16-224"


@cache
def _siglip():
    from transformers import AutoModel, AutoProcessor
    return AutoModel.from_pretrained(SIGLIP_MODEL).eval(), AutoProcessor.from_pretrained(SIGLIP_MODEL)


def _normalize(x: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(x, dim=-1).numpy().astype(np.float32)


@torch.inference_mode()
def embed_images(images: list) -> np.ndarray:
    """PIL RGB images -> (N, 768) unit vectors."""
    model, processor = _siglip()
    # transformers 5 returns a model output; the image vector is pooler_output.
    return _normalize(model.get_image_features(**processor(images=images, return_tensors="pt")).pooler_output)


@torch.inference_mode()
def embed_texts(texts: list[str]) -> np.ndarray:
    """Strings -> (N, 768) unit vectors. SigLIP was trained on 64-token padded text."""
    model, processor = _siglip()
    inputs = processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    return _normalize(model.get_text_features(**inputs).pooler_output)
