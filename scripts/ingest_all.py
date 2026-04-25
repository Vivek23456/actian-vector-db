#!/usr/bin/env python3
"""CLI: ensure collections + ingest sample manuals and images."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ.setdefault("FIELDMIND_DATA", str(_ROOT / "data" / "sample"))

from fieldmind.ingest import ingest_images, ingest_manuals  # noqa: E402


def main() -> None:
    n = ingest_manuals()
    m = ingest_images()
    print(f"Ingested manual chunks: {n}  images: {m}")


if __name__ == "__main__":
    main()
