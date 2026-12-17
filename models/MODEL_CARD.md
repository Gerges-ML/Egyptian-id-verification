# Model card: three fine-tuned YOLOv8 detectors

All three models are **fine-tuned from COCO-pretrained YOLOv8 weights** (`pretrained: True`) with
Ultralytics. Everything below was read from the metadata stored inside the checkpoints themselves.

| File | Task | Base weights | Training data (folder name in the recorded `data.yaml` path) | Epochs | Batch | Image size | lr0 | Trained (UTC) | Ultralytics |
|---|---|---|---|---|---|---|---|---|---|
| `card_detector.pt` | Find the card and its side/orientation | `yolov8n.pt` | `National-ID-7` | 40 | 16 | 640 | 0.01 | 2024-08-15 | 8.2.78 |
| `field_detector.pt` | Find regions on the card (names, number, photo, ...) | `yolov8n.pt` | `Egyptian-ID-Detectr-3` | 30 | 32 | 640 | 0.005 | 2024-08-14 | 8.2.77 |
| `digit_detector.pt` | Detect each digit `0`-`9` of the number | `yolov8s.pt` | `arabic-numbers-2` | 20 | 16 | 640 | 0.01 | 2024-08-14 | 8.2.77 |

Common settings: optimizer `auto`, seed 0, patience 100, mosaic closed for the last 10 epochs.

## Metrics stored in the checkpoints

These are the **validation-set** metrics of the final training epoch, as saved by Ultralytics.
They come from the validation split of the training dataset, not from an independent test set,
and not from photos taken with a phone in real conditions.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `card_detector.pt` | 0.975 | 0.979 | 0.994 | 0.947 |
| `field_detector.pt` | 0.901 | 0.951 | 0.974 | 0.761 |
| `digit_detector.pt` | 0.989 | 0.995 | 0.993 | 0.756 |

## Classes

- **Card (8):** `front-up`, `front-left`, `front-right`, `front-bottom`, `back-up`, `back-left`,
  `back-right`, `back-bottom` (side and orientation of the card).
- **Fields (31):** `address`, `dob`, `expiry`, `firstName`, `lastName`, `nid`, `nid_back`, `issue`,
  `job`, `photo`, `poe`, `serial`, `demo`, `front_logo`, `watermark_tut`, plus an `invalid_*` variant of
  most of them. The application only uses `firstName`, `lastName`, `nid` and `photo`.
- **Digits (10):** `0` to `9`.

## Intended use

Educational / research prototype for reading the front of an Egyptian national ID card.

## Limitations

- Dataset sources, licenses and split sizes are **not recorded in the checkpoints**. They must be
  confirmed and listed here by the author before redistribution.
- No evaluation on an independent, real-world test set has been done. Do not read the table above as
  end-to-end accuracy of the application.
- Only the front side is supported. Heavily rotated, blurred, glared or partially hidden cards will
  reduce quality. The `invalid_*` classes are not used and are not a fraud detector.
- The weights are covered by the Ultralytics **AGPL-3.0** license (stored in the checkpoints).

## Dataset records

Sources, licenses and image counts are not yet confirmed. With the dataset folders available, run
`python -m scripts.dataset_info <folder> ...` and paste its table here. Confirm each license on the
source page.

## Reproducing

See `training/README.md`. The datasets themselves are not included in this repository.
