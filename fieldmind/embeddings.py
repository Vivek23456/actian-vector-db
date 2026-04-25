from __future__ import annotations

from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _text_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@lru_cache(maxsize=1)
def _clip_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_texts(model_name: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
    m = _text_model(model_name)
    vecs: np.ndarray = m.encode(  # type: ignore[assignment]
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    if isinstance(vecs, np.ndarray) and vecs.ndim == 1:
        return [vecs.astype(float).tolist()]
    return [row.astype(float).tolist() for row in vecs]  # type: ignore[union-attr]


def embed_text_query(model_name: str, text: str) -> list[float]:
    return embed_texts(model_name, [text])[0]


def embed_image(model_name: str, image: Image.Image | str | bytes) -> list[float]:
    m = _clip_model(model_name)
    if isinstance(image, (str, bytes)):
        im = _load_pil(image)
    else:
        im = image.convert("RGB")
    v = m.encode(  # type: ignore[operator]
        im, normalize_embeddings=True
    )
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return v.astype(float).tolist()
    return v[0].astype(float).tolist()  # type: ignore[union-attr, index]


def _load_pil(src: str | bytes) -> Image.Image:
    if isinstance(src, str):
        return Image.open(src).convert("RGB")
    return Image.open(BytesIO(src)).convert("RGB")


def clear_embed_cache() -> None:
    _text_model.cache_clear()
    _clip_model.cache_clear()
