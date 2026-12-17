"""Summarise downloaded YOLO datasets as Markdown rows for the model card.

    python -m scripts.dataset_info path/to/National-ID-7 path/to/arabic-numbers-2

Roboflow exports record the project URL and license in data.yaml.
"""

from __future__ import annotations

import argparse
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
HEADER = "| Dataset | Source | License | Train | Valid | Test |\n|---|---|---|---:|---:|---:|"


def count_images(folder: Path) -> int:
    return sum(p.suffix.lower() in IMAGE_SUFFIXES for p in folder.glob("*"))


def describe(dataset: Path) -> str:
    import yaml

    data = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8")) or {}
    meta = data.get("roboflow") or {}
    cells = [
        dataset.resolve().name,
        meta.get("url", "not recorded"),
        meta.get("license", "not recorded"),
        *(str(count_images(dataset / split / "images")) for split in SPLITS),
    ]
    return "| " + " | ".join(cells) + " |"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args(argv)
    print(HEADER)
    for dataset in args.datasets:
        print(describe(dataset))


if __name__ == "__main__":
    main()
