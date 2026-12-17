"""Make a shareable GIF of the pipeline on your own card.

    python -m scripts.make_demo samples/private/card.jpg

The GIF is drawn on a blank canvas: only box positions and field labels come from
the photo. No card pixels and no read values are copied into it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SHOWN = {"firstName": "First name", "lastName": "Last name", "nid": "National ID", "photo": "Photo"}
WIDTH = 900


def render(size, boxes: dict[str, tuple], confidences: dict[str, float]) -> list[Image.Image]:
    """One frame per stage. ``size`` is (width, height) of the detected card."""
    scale = WIDTH / size[0]
    height = round(size[1] * scale)
    canvas = Image.new("RGB", (WIDTH, height + 60), (11, 18, 32))
    ImageDraw.Draw(canvas).rectangle((8, 8, WIDTH - 9, height - 9), fill=(30, 41, 59))
    font = ImageFont.load_default(size=22)

    def frame(title: str) -> Image.Image:
        picture = canvas.copy()
        ImageDraw.Draw(picture).text((16, height + 16), title, font=font, fill=(248, 250, 252))
        return picture

    frames = [frame("1. Card located (contents hidden)")]
    for name, label in SHOWN.items():
        if name not in boxes:
            continue
        box = [round(v * scale) for v in boxes[name]]
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(box, outline=(52, 211, 153), width=3)
        text = f"{label} {confidences[name]:.0%}"
        draw.text((box[0] + 6, box[1] + 4), text, font=font, fill=(52, 211, 153))
        frames.append(frame(f"2. Field detected: {label}"))
    frames.append(frame("3. Values are read locally and hidden in this demo"))
    return frames


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/images/demo.gif"))
    args = parser.parse_args(argv)

    import cv2

    from egyptian_id.pipeline import IdPipeline

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit("could not read the image")
    pipeline = IdPipeline()
    card = pipeline.cards.detect(image)
    if card is None:
        raise SystemExit("no card detected; try a sharper, straight photo")
    x1, y1, x2, y2 = card.box
    crop = image[y1:y2, x1:x2]
    fields = pipeline.fields.detect(crop)
    if not SHOWN.keys() & fields.keys():
        raise SystemExit("no fields detected; try a sharper, straight photo")
    frames = render(
        (x2 - x1, y2 - y1),
        {name: d.box for name, d in fields.items()},
        {name: d.confidence for name, d in fields.items()},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=900, loop=0)
    print(f"Saved {args.output}. Look at it before you publish it.")


if __name__ == "__main__":
    main()
