"""End-to-end evaluation on consented card photos. Prints totals only, never card data.

    python -m scripts.evaluate samples/private/labels.csv

The UTF-8 CSV has the columns: image,national_id,first_name,last_name,consent
Image paths are relative to the CSV. Only rows with consent=yes are accepted.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

from egyptian_id.nid import normalize_digits

COLUMNS = {"image", "national_id", "first_name", "last_name", "consent"}


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; honest for small samples."""
    p, scale = successes / total, 1 + z * z / total
    centre = (p + z * z / (2 * total)) / scale
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def load_labels(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("the label file has no rows")
    for number, row in enumerate(rows, 2):
        if (row["consent"] or "").strip().lower() != "yes":
            raise ValueError(f"line {number}: consent is not 'yes'")
        if len(normalize_digits(row["national_id"])) != 14:
            raise ValueError(f"line {number}: the labelled national ID must have 14 digits")
    return rows


def evaluate(rows, root: Path, pipeline, load_image) -> dict[str, float]:
    total = len(rows)
    cards = exact = digit_errors = 0
    errors = {"first_name": 0, "last_name": 0}
    characters = dict.fromkeys(errors, 0)
    seconds = 0.0
    for number, row in enumerate(rows, 2):
        image = load_image(root / row["image"])
        if image is None:
            raise ValueError(f"line {number}: could not read the image")
        start = time.perf_counter()
        reading = pipeline.analyze_card(image).reading
        seconds += time.perf_counter() - start
        truth = normalize_digits(row["national_id"])
        found = normalize_digits(reading.national_id)
        cards += reading.card_found
        exact += truth == found
        digit_errors += edit_distance(truth, found)
        for field in errors:
            expected = " ".join(row[field].split())
            errors[field] += edit_distance(expected, " ".join(getattr(reading, field).split()))
            characters[field] += len(expected)
    low, high = wilson_interval(exact, total)
    return {
        "images": total,
        "card_detection_rate": cards / total,
        "national_id_exact": exact / total,
        "national_id_ci_low": low,
        "national_id_ci_high": high,
        "digit_error_rate": digit_errors / (14 * total),
        "first_name_cer": errors["first_name"] / max(1, characters["first_name"]),
        "last_name_cer": errors["last_name"] / max(1, characters["last_name"]),
        "mean_seconds": seconds / total,
    }


def to_markdown(m: dict[str, float]) -> str:
    interval = f"{m['national_id_ci_low']:.1%} to {m['national_id_ci_high']:.1%}"
    return "\n".join(
        [
            "| Metric | Value |",
            "|---|---:|",
            f"| Card photos | {m['images']} |",
            f"| Card detection rate | {m['card_detection_rate']:.1%} |",
            f"| National ID exactly right | {m['national_id_exact']:.1%} |",
            f"| 95% confidence interval | {interval} |",
            f"| Digit error rate | {m['digit_error_rate']:.1%} |",
            f"| First name character error rate | {m['first_name_cer']:.1%} |",
            f"| Last name character error rate | {m['last_name_cer']:.1%} |",
            f"| Mean seconds per image (includes model loading) | {m['mean_seconds']:.2f} |",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args(argv)

    import cv2

    from egyptian_id.pipeline import IdPipeline

    rows = load_labels(args.labels)
    metrics = evaluate(rows, args.labels.parent, IdPipeline(), lambda p: cv2.imread(str(p)))
    print(to_markdown(metrics))


if __name__ == "__main__":
    main()
