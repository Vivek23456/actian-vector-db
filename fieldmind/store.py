from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from fieldmind.config import get_settings, Settings

log = logging.getLogger(__name__)


@dataclass
class VectorHit:
    id: int
    score: float
    payload: dict[str, Any]


def ping() -> None:
    """Raises if client or server unavailable."""
    _import_client()
    ensure_collections()
    with vectorai_client() as c:
        _ = c


def _import_client():
    try:
        from actian_vectorai import (  # type: ignore[import-not-found]
            Distance,
            PointStruct,
            VectorAIClient,
            VectorParams,
        )

        return VectorAIClient, VectorParams, Distance, PointStruct
    except ImportError as e:
        raise RuntimeError(
            "Install the Actian client:  pip install actian-vectorai\n"
            "Per hackathon quickstart, this ships with the VectorAI DB materials."
        ) from e


def stable_point_id(key: str) -> int:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:15], 16)
    return (h % (2**63 - 1)) or 1


@contextmanager
def vectorai_client() -> Iterator[Any]:
    s = get_settings()
    VectorAIClient, _, _, _ = _import_client()
    with VectorAIClient(s.vectorai_host) as client:
        yield client


def ensure_collections(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    VectorAIClient, VectorParams, Distance, _ = _import_client()
    with VectorAIClient(settings.vectorai_host) as client:
        _ensure_one(
            client, settings.text_collection, 384, Distance, VectorParams
        )
        _ensure_one(
            client, settings.image_collection, 512, Distance, VectorParams
        )


def _ensure_one(
    client: Any, name: str, size: int, Distance: Any, VectorParams: Any
) -> None:
    vp = VectorParams(size=size, distance=Distance.Cosine)
    try:
        client.collections.create(name, vectors_config=vp)
        log.info("Created collection %s (dim=%s)", name, size)
    except Exception as e:
        msg = str(e).lower()
        if "exists" in msg or "already" in msg or _is_already_exists(e):
            log.debug("Collection %s already present", name)
        else:
            raise


def _is_already_exists(e: BaseException) -> bool:
    try:
        from grpc import RpcError, StatusCode

        if isinstance(e, RpcError):
            return e.code() == StatusCode.ALREADY_EXISTS
    except Exception:
        pass
    return False


def upsert_text_points(
    collection: str, points: list[tuple[str, list[float], dict[str, Any]]]
) -> None:
    """points: (point_key, vector, payload) — key used for stable int id."""
    _, _, _, PointStruct = _import_client()
    structs: list = []
    for key, vector, payload in points:
        pid = stable_point_id(f"text:{key}")
        structs.append(PointStruct(id=pid, vector=vector, payload=payload))
    with vectorai_client() as client:
        client.points.upsert(collection, structs)


def upsert_image_points(
    collection: str, points: list[tuple[str, list[float], dict[str, Any]]]
) -> None:
    _, _, _, PointStruct = _import_client()
    structs = []
    for key, vector, payload in points:
        pid = stable_point_id(f"img:{key}")
        structs.append(PointStruct(id=pid, vector=vector, payload=payload))
    with vectorai_client() as client:
        client.points.upsert(collection, structs)


def search_points(
    collection: str, vector: list[float], limit: int = 20
) -> list[VectorHit]:
    with vectorai_client() as client:
        raw = client.points.search(
            collection,
            vector=vector,
            limit=limit,
        )
    return _normalize_hits(raw)


def _normalize_hits(raw: Any) -> list[VectorHit]:
    out: list[VectorHit] = []
    for item in raw or []:
        pl = _get(item, "payload", {})
        if not isinstance(pl, dict):
            pl = dict(pl) if pl else {}
        out.append(
            VectorHit(
                id=int(_get(item, "id", 0)),
                score=float(_get(item, "score", 0.0) or 0.0),
                payload=pl,
            )
        )
    return out


def _get(obj: Any, name: str, default: Any) -> Any:
    if hasattr(obj, name):
        return getattr(obj, name, default)
    if isinstance(obj, dict):
        return obj.get(name, default)
    return default
