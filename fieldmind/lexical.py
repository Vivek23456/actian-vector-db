from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from rank_bm25 import BM25Okapi
from fieldmind.config import get_settings, Settings


@dataclass
class Bm25Corpus:
    """In-memory BM25 over loaded chunks. Persisted to JSONL for restarts without re-ingest."""

    chunk_ids: list[str] = field(default_factory=list)
    tokenized: list[list[str]] = field(default_factory=list)
    _bm25: BM25Okapi | None = None

    @classmethod
    def from_jsonl(cls, path: Path) -> "Bm25Corpus":
        c = cls()
        if not path.is_file():
            return c
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                c.chunk_ids.append(str(o["chunk_id"]))
                c.tokenized.append(list(o["tokens"]))
        c._rebuild()
        return c

    def add(self, chunk_id: str, text: str) -> None:
        toks = _tokenize(text)
        if chunk_id in self.chunk_ids:
            i = self.chunk_ids.index(chunk_id)
            self.tokenized[i] = toks
        else:
            self.chunk_ids.append(chunk_id)
            self.tokenized.append(toks)
        self._rebuild()

    def _rebuild(self) -> None:
        if not self.tokenized:
            self._bm25 = None
            return
        self._bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, topk: int = 20) -> list[dict[str, object]]:
        if not self._bm25:
            return []
        toks = _tokenize(query)
        scores = self._bm25.get_scores(toks) if toks else []
        if len(scores) == 0:
            return []
        order = list(range(len(scores)))
        order.sort(key=lambda i: float(scores[i]), reverse=True)
        ranked = order[:topk]
        out: list[dict[str, object]] = []
        for r in ranked:
            cid = self.chunk_ids[r]
            out.append(
                {
                    "key": cid,
                    "bm25": float(scores[r]),
                    "payload": {"chunk_id": cid, "source": "bm25"},
                }
            )
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for cid, toks in zip(self.chunk_ids, self.tokenized):
                f.write(json.dumps({"chunk_id": cid, "tokens": toks}, ensure_ascii=False) + "\n")


def _tokenize(text: str) -> list[str]:
    t = re.sub(r"[^\w\s-]", " ", (text or "").lower(), flags=re.UNICODE)
    return [w for w in t.split() if len(w) > 1]


def load_corpus(s: Settings | None = None) -> Bm25Corpus:
    s = s or get_settings()
    return Bm25Corpus.from_jsonl(s.chunks_jsonl)


def persist_corpus(c: Bm25Corpus, s: Settings | None = None) -> None:
    s = s or get_settings()
    c.save(s.chunks_jsonl)
