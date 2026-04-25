#!/usr/bin/env python3
"""Create a small demo PNG + caption for multimodal ingest (no network)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "data" / "sample" / "images"
    root.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (256, 256), (40, 42, 54))
    d = ImageDraw.Draw(im)
    d.rectangle([32, 32, 224, 224], outline=(255, 121, 198), width=4)
    d.line([48, 208, 208, 48], fill=(255, 85, 85), width=5)
    path = root / "demo_crack.png"
    im.save(path)
    cap = root / "demo_crack.txt"
    cap.write_text(
        "asset: hydrau_unit_h22\nvisible crack pattern on painted surface; compare to case drain line stress failures P/N A7-VALVE bank\n",
        encoding="utf-8",
    )
    print("Wrote", path, "and", cap)


if __name__ == "__main__":
    main()
