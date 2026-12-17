"""Headless command line: read an ID image and optionally compare an entered number.

Example:
    python -m egyptian_id.cli path/to/card.jpg --nid 29901010123453 --json
"""

from __future__ import annotations

import argparse
import json
import sys

from .nid import national_ids_match


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read an Egyptian ID card image.")
    parser.add_argument("image", help="path to a photo or scan of the card front")
    parser.add_argument("--nid", help="national ID number to compare with the one read")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args(argv)

    import cv2

    image = cv2.imread(args.image)
    if image is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 2

    from .pipeline import IdPipeline

    analysis = IdPipeline().analyze_card(image)
    r = analysis.reading
    info = r.national_id_info
    out = {
        "card_found": r.card_found,
        "side": r.side,
        "orientation": r.orientation,
        "name": r.full_name,
        "national_id": r.national_id,
        "national_id_well_formed": info is not None,
        "birth_date": info.birth_date.isoformat() if info else None,
        "gender": info.gender if info else None,
        "governorate": info.governorate if info else None,
        "portrait_found": analysis.face_embedding is not None,
    }
    exit_code = 0
    if args.nid:
        out["national_id_matches_entered"] = national_ids_match(args.nid, r.national_id)
        exit_code = 0 if out["national_id_matches_entered"] else 1

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for key, value in out.items():
            print(f"{key}: {value}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
