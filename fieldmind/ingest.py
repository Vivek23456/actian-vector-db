from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fieldmind import embeddings as E
from fieldmind.config import get_settings, Settings
from fieldmind.lexical import Bm25Corpus, load_corpus
from fieldmind.store import ensure_collections, upsert_image_points, upsert_text_points


def chunk_text(text: str, max_chars: int = 800, overlap: int = 80) -> list[str]:
    t = re.sub(r"\r\n", "\n", text).strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]
    out: list[str] = []
    i = 0
    while i < len(t):
        chunk = t[i : i + max_chars]
        out.append(chunk.strip())
        i += max_chars - overlap
    return [c for c in out if c]


def ingest_manuals(data_dir: Path | None = None) -> int:
    s = get_settings()
    root = (data_dir or s.data_dir).resolve()
    manuals = root / "manuals"
    if not manuals.is_dir():
        manuals.mkdir(parents=True, exist_ok=True)
    ensure_collections()
    if root == s.data_dir:
        bm = load_corpus() if s.chunks_jsonl.is_file() else Bm25Corpus()
    else:
        alt = root / "bm25_corpus.jsonl"
        bm = Bm25Corpus.from_jsonl(alt) if alt.is_file() else Bm25Corpus()
    batch: list[tuple[str, list[float], dict[str, Any]]] = []
    all_chunks: list[str] = []
    all_meta: list[dict] = []
    for md_path in sorted(manuals.glob("**/*.md")):
        text = md_path.read_text(encoding="utf-8", errors="replace")
        try:
            rel = str(md_path.relative_to(root))
        except ValueError:
            rel = str(md_path)
        for i, ch in enumerate(chunk_text(text)):
            chunk_id = f"{rel}#{i}"
            asset, part_nos = _extract_metadata(ch)
            all_chunks.append(ch)
            all_meta.append(
                {
                    "chunk_id": chunk_id,
                    "text": ch,
                    "source": rel,
                    "asset": asset,
                    "part_nos": part_nos,
                    "type": "manual",
                }
            )
    if not all_chunks:
        return 0
    vecs = E.embed_texts(s.text_model, all_chunks, batch_size=16)
    for v, p in zip(vecs, all_meta, strict=True):
        bid = p["chunk_id"]
        batch.append((str(bid), v, p))
    step = 32
    for j in range(0, len(batch), step):
        upsert_text_points(s.text_collection, batch[j : j + step])
    for p, ch in zip(all_meta, all_chunks, strict=True):
        bm.add(str(p["chunk_id"]), ch)
    if root == s.data_dir:
        bm.save(s.chunks_jsonl)
    else:
        bm.save(root / "bm25_corpus.jsonl")
    _write_state(
        s,
        {
            "last_ingest": "manuals",
            "chunks": len(all_meta),
            "data_dir": str(s.data_dir),
        },
    )
    return len(all_meta)


def _extract_metadata(chunk: str) -> tuple[str, str]:
    m = re.search(
        r"asset:\s*([^\n]+)", chunk, re.I
    ) or re.search(
        r"equipment:\s*([^\n]+)", chunk, re.I
    )
    asset = (m.group(1).strip() if m else "unknown")
    parts = re.findall(
        r"\b(?:P/?N|part)\s*[#:]?\s*([A-Z0-9-]{4,})", chunk, re.I
    )
    pns = ", ".join(dict.fromkeys(parts)) if parts else ""
    return asset, pns


def _write_state(st: Settings, extra: dict[str, Any]) -> None:
    p = st.state_path
    p.parent.mkdir(parents=True, exist_ok=True)
    cur: dict = {}
    if p.is_file():
        try:
            cur = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    cur.update(extra)
    p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ingest_images(data_dir: Path | None = None) -> int:
    s = get_settings()
    base = (data_dir or s.data_dir).resolve()
    ims = base / "images"
    if not ims.is_dir():
        ims.mkdir(parents=True, exist_ok=True)
    ensure_collections()
    n = 0
    for im_path in sorted(ims.glob("**/*")):
        if im_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            continue
        rel = str(im_path.relative_to(base))
        key = f"img:{rel}"
        from PIL import Image

        with Image.open(im_path) as im:
            vec = E.embed_image(s.image_model, im.convert("RGB"))
        cap_path = im_path.with_suffix(".txt")
        caption = ""
        if cap_path.is_file():
            caption = cap_path.read_text(encoding="utf-8", errors="replace").strip()
        asset = "unknown"
        m = re.search(r"asset:\s*([^\n]+)", caption, re.I)
        if m:
            asset = m.group(1).strip()
        payload: dict[str, Any] = {
            "chunk_id": key,
            "image_relpath": rel,
            "caption": caption,
            "text": caption,
            "asset": asset,
            "type": "image",
        }
        upsert_image_points(
            s.image_collection,
            [(key, vec, payload)],
        )
        n += 1
    if n:
        _write_state(s, {"images": n})
    return n
