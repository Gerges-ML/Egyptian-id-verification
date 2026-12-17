"""Re-train one of the three detectors with the settings recorded in the released checkpoints.

Example:
    python training/train.py card --data /path/to/National-ID-7/data.yaml

The datasets are NOT part of this repository: download them yourself (see models/MODEL_CARD.md)
and check their licenses first. Requires `pip install ultralytics` and, realistically, a GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PRESETS = json.loads((Path(__file__).with_name("presets.json")).read_text())
NAMES = {"card": "card_detector", "field": "field_detector", "digit": "digit_detector"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=NAMES)
    parser.add_argument("--data", required=True, help="path to the dataset's data.yaml")
    parser.add_argument("--project", default="runs", help="output folder")
    args = parser.parse_args()

    preset = PRESETS[NAMES[args.model]]
    from ultralytics import YOLO

    YOLO(preset["base"]).train(
        data=args.data,
        epochs=preset["epochs"],
        batch=preset["batch"],
        imgsz=preset["imgsz"],
        lr0=preset["lr0"],
        seed=preset["seed"],
        patience=preset["patience"],
        project=args.project,
        name=NAMES[args.model],
    )


if __name__ == "__main__":
    main()
