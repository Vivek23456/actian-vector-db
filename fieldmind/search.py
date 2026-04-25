from __future__ import annotations

import httpx
from dataclasses import dataclass
from typing import Any

from PIL import Image

from fieldmind import embeddings as E
from fieldmind.config import get_settings, Settings
from fieldmind.lexical import load_corpus
from fieldmind.rrf import RrfItem, reciprocal_rank_fusion
from fieldmind.store import search_points, VectorHit


@dataclass
class FusedResult:
    rank: int
    chunk_id: str
    rrf_score: float
    text: str
    source: str
    kind: str
    image_relpath: str | None
    asset: str
    part_nos: str


def _kget(x: Any) -> str:
    if isinstance(x, VectorHit):
        return str((x.payload or {}).get("chunk_id") or x.id)
    if isinstance(x, dict) and x.get("key") is not None:
        return str(x["key"])
    pl = (x or {}).get("payload") or {}
    if isinstance(pl, dict) and pl.get("chunk_id"):
        return str(pl["chunk_id"])
    return str((x or {}).get("id", ""))


def _build_payload_index(hits: list[VectorHit]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for h in hits:
        cid = (h.payload or {}).get("chunk_id")
        if cid is not None:
            out[str(cid)] = dict(h.payload or {})
    return out


def _apply_filters(
    items: list[RrfItem], by_cid: dict[str, dict[str, Any]], asset: str | None, part: str | None
) -> list[RrfItem]:
    if (not asset or asset == "all") and not (part and part.strip()):
        return items
    kept: list[RrfItem] = []
    for it in items:
        pl = dict(by_cid.get(it.key, {}))
        det = (it.details or {}) if isinstance(it.details, dict) else {}
        if isinstance(det.get("payload"), dict):
            pl = {**det["payload"], **pl}
        a = (pl.get("asset") or "unknown")
        if asset and asset != "all" and a.lower() != str(asset).lower():
            continue
        if part and part.strip():
            blob = " ".join(
                [str(pl.get("part_nos", "")), str(pl.get("text", ""))]
            )
            if part.lower() not in blob.lower():
                continue
        kept.append(it)
    return kept


def hybrid_text_search(
    query: str,
    *,
    topk: int = 12,
    k_rrf: int = 60,
    asset: str | None = None,
    part_substr: str | None = None,
) -> list[FusedResult]:
    s = get_settings()
    vq = E.embed_text_query(s.text_model, query)
    vec_hits: list[VectorHit] = search_points(
        s.text_collection, vq, limit=max(40, topk * 3)
    )
    by_cid = _build_payload_index(vec_hits)
    bm = load_corpus()
    lex_hits = bm.search(query, topk=max(40, topk * 3))

    fused = reciprocal_rank_fusion(
        [("semantic", vec_hits), ("lexical", lex_hits)],
        k=k_rrf,
        key_getter=_kget,
    )
    fused = _apply_filters(fused, by_cid, asset, part_substr)[: topk * 2]

    out: list[FusedResult] = []
    for i, it in enumerate(fused[: topk * 2], start=1):
        pl = dict(by_cid.get(it.key, {}))
        d = (it.details or {}) if isinstance(it.details, dict) else {}
        if isinstance(d.get("payload"), dict):
            pl = {**d["payload"], **pl}
        text = (pl.get("text") or d.get("text") or "") or ""
        out.append(
            FusedResult(
                rank=i,
                chunk_id=it.key,
                rrf_score=it.rrf,
                text=str(text)[:8000],
                source=str(pl.get("source", "")),
                kind=str(pl.get("type", "manual")),
                image_relpath=pl.get("image_relpath")
                if pl.get("type") == "image"
                else None,
                asset=str(pl.get("asset", "unknown")),
                part_nos=str(pl.get("part_nos", "")),
            )
        )
    return out


def multimodal_search(
    query: str, image: Image.Image | None, *, topk: int = 8, k_rrf: int = 60
) -> list[FusedResult]:
    s = get_settings()
    tq = E.embed_text_query(s.text_model, query)
    text_hits: list[VectorHit] = search_points(s.text_collection, tq, limit=30)
    by_cid = _build_payload_index(text_hits)
    rlists: list[tuple[str, list]] = [("text_semantic", list(text_hits))]

    if image is not None:
        iq = E.embed_image(s.image_model, image.convert("RGB"))
        im_hits: list[VectorHit] = search_points(s.image_collection, iq, limit=20)
        rlists.append(("image_clip", list(im_hits)))
        for h in im_hits:
            cid = (h.payload or {}).get("chunk_id")
            if cid is not None:
                by_cid[str(cid)] = dict(h.payload or {})

    fused = reciprocal_rank_fusion(rlists, k=k_rrf, key_getter=_kget)[: topk * 2]

    out: list[FusedResult] = []
    for i, it in enumerate(fused[: topk * 2], start=1):
        pl = dict(by_cid.get(it.key, {}))
        d = (it.details or {}) if isinstance(it.details, dict) else {}
        if isinstance(d.get("payload"), dict):
            pl = {**d["payload"], **pl}
        text = (
            pl.get("text")
            or pl.get("caption")
            or pl.get("image_relpath")
            or it.key
        ) or ""
        out.append(
            FusedResult(
                rank=i,
                chunk_id=it.key,
                rrf_score=it.rrf,
                text=str(text)[:8000],
                source=str(
                    pl.get("source", pl.get("image_relpath", "")) or pl.get("image_relpath", "")
                ),
                kind=str(pl.get("type", "fused")),
                image_relpath=pl.get("image_relpath")
                if pl.get("type") == "image" or "img:" in it.key
                else None,
                asset=str(pl.get("asset", "unknown")),
                part_nos=str(pl.get("part_nos", "")),
            )
        )
    return out


def ollama_answer(
    question: str, context_blocks: list[str], settings: Settings | None = None
) -> str | None:
    s = settings or get_settings()
    if not s.ollama_url:
        return None
    ctx = "\n\n".join(
        f"[{i+1}] {c}" for i, c in enumerate(context_blocks if context_blocks else [])
    )
    prompt = f"""You are a field service assistant. Use ONLY the context below. If unsure, say you need more data.

Context:
{ctx}

Question: {question}
Answer briefly and step-by-step. Mention part numbers if present in context."""
    try:
        with httpx.Client(timeout=120.0) as client:
            r = client.post(
                f"{s.ollama_url.rstrip('/')}/api/generate",
                json={"model": s.ollama_model, "prompt": prompt, "stream": False},
            )
        r.raise_for_status()
        data = r.json()
        return (data.get("response") or "").strip() or None
    except Exception:
        return None
