from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class RrfItem:
    """Fused result after reciprocal rank fusion."""

    key: str
    rrf: float
    source: str
    details: dict[str, Any]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[Any]]],
    k: int = 60,
    key_getter: Any | None = None,
) -> list[RrfItem]:
    """
    RRF: score(d) = sum 1 / (k + rank(d)) across lists.

    ranked_lists: list of (name, items) where each item has a stable id from key_getter,
    or item is a dict with key 'key' in payload, or has .id as fallback.
    """
    scores: dict[str, float] = {}
    meta: dict[str, dict[str, Any]] = {}

    for name, items in ranked_lists:
        for rank, item in enumerate(items):
            key = _item_key(item, key_getter)
            if not key:
                continue
            add = 1.0 / (k + rank + 1)
            scores[key] = scores.get(key, 0.0) + add
            m = meta.get(key) or {"sources": set(), "per_source_rank": {}}
            if isinstance(m["sources"], set):
                m["sources"].add(name)
            m["per_source_rank"][name] = rank + 1
            if "details" not in m:
                m["details"] = _item_details(item)
            meta[key] = m

    out: list[RrfItem] = []
    for key, r in sorted(scores.items(), key=lambda x: -x[1]):
        m = meta[key]
        srcs = m.get("sources", set())
        out.append(
            RrfItem(
                key=key,
                rrf=r,
                source=",".join(sorted(str(s) for s in srcs)),
                details=m.get("details", {}),
            )
        )
    return out


def _item_key(item: Any, key_getter: Any | None) -> str:
    if key_getter is not None:
        return str(key_getter(item))
    if isinstance(item, dict) and item.get("key") is not None:
        return str(item["key"])
    pl = _payload(item)
    if isinstance(pl, dict) and "chunk_id" in pl:
        return str(pl["chunk_id"])
    if hasattr(item, "id"):
        return str(getattr(item, "id", ""))
    return ""


def _payload(item: Any) -> dict | None:
    if hasattr(item, "payload"):
        p = getattr(item, "payload", None)
        return p if isinstance(p, dict) else None
    if isinstance(item, dict) and "payload" in item:
        p = item["payload"]
        return p if isinstance(p, dict) else None
    return None


def _item_details(item: Any) -> dict[str, Any]:
    pl = _payload(item) or {}
    if hasattr(item, "score"):
        return {"payload": pl, "score": float(getattr(item, "score", 0) or 0)}
    if isinstance(item, dict) and "bm25" in item:
        return item
    return {"payload": pl}
