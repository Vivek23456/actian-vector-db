from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Load from environment; all defaults work for local hackathon dev."""

    vectorai_host: str
    # gRPC, e.g. localhost:50051
    data_dir: Path
    text_collection: str
    image_collection: str
    ollama_url: str | None
    ollama_model: str
    # Embedding models (all local, no API keys)
    text_model: str
    image_model: str

    @property
    def state_path(self) -> Path:
        p = self.data_dir / ".fieldmind_state.json"
        return p

    @property
    def chunks_jsonl(self) -> Path:
        return self.data_dir / "bm25_corpus.jsonl"


def get_settings() -> Settings:
    root = Path(__file__).resolve().parent.parent
    data = Path(os.environ.get("FIELDMIND_DATA", str(root / "data" / "sample"))).resolve()
    return Settings(
        vectorai_host=os.environ.get("VECTORAI_GRPC", "localhost:50051"),
        data_dir=data,
        text_collection=os.environ.get("FIELDMIND_TEXT_COLLECTION", "fieldmind_manuals_text"),
        image_collection=os.environ.get("FIELDMIND_IMAGE_COLLECTION", "fieldmind_vision"),
        ollama_url=(os.environ.get("OLLAMA_BASE_URL") or "").strip() or None,
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
        text_model=os.environ.get(
            "FIELDMIND_TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        image_model=os.environ.get("FIELDMIND_IMAGE_MODEL", "clip-ViT-B-32"),
    )
