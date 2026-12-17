<div align="center">

<img src="assets/banner.svg" alt="Egyptian ID Verification" width="100%">

<br>

[![CI](https://github.com/Gerges-ML/egyptian-id-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Gerges-ML/egyptian-id-verification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-fine--tuned-00BFA5)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Code style](https://img.shields.io/badge/lint-ruff-D7FF64)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)
![Status](https://img.shields.io/badge/status-educational%20prototype-orange)

**[Overview](#overview) · [Pipeline](#how-it-works) · [Results](#model-results) · [REST API](#rest-api) · [Design decisions](#engineering-decisions) · [Quick start](#quick-start) · [Limitations](#limitations) · [العربية](README.ar.md)**

</div>

---

## Overview

Registration and onboarding flows often start with a person typing their national ID number by hand.
This project automates the first step: it **reads the front of an Egyptian national ID card from a photo**
and, experimentally, **checks that the person in front of a webcam resembles the portrait on the card**.

| | |
|---|---|
| **Problem** | Extract name and national number from a card photo, validate the number, and compare the portrait with a live face |
| **Approach** | A cascade of three YOLOv8 detectors (card → fields → digits), EasyOCR for names, InsightFace embeddings for faces |
| **My contribution** | Trained the three detectors, designed the pipeline, rewrote the original prototype into a tested package (see [CHANGELOG](CHANGELOG.md)) |
| **Honest scope** | Educational prototype: no liveness check, no authenticity check, no end-to-end evaluation yet |

> [!WARNING]
> This is a learning and portfolio project. It cannot tell whether a card is genuine and it has no
> anti-spoofing protection. **Do not use it to make real identity decisions.** See [Limitations](#limitations).

## Highlights

- **Three fine-tuned detectors** with recorded training settings and validation metrics ([model card](models/MODEL_CARD.md)).
- **Digit-level reading of the national number**: each digit is detected and ordered left to right, instead of running generic OCR on a number.
- **National ID decoding**: birth date, gender and governorate from the 14 digits, with Arabic-Indic digit support.
- **Robust face decision**: median similarity over five seconds of frames with a minimum frame count, not a single lucky frame.
- **Engineering hygiene**: lazy model loading, 33 tests that run without downloading any model, ruff lint and format checks, CI, and REST API, CLI and GUI entry points.
- **Written for reviewers**: every claim in this README maps to code, a test, or the model card, and the limits are stated up front.

## How it works

<img src="assets/architecture.svg" alt="Processing pipeline" width="100%">

<br>

<img src="assets/detections.svg" alt="What each detector looks for" width="100%">

### What is fine-tuned and what is not

| Component | Status |
|---|---|
| Card detector, field detector, digit detector (YOLOv8) | **Fine-tuned** from COCO-pretrained YOLOv8 weights on custom datasets |
| Face embeddings (InsightFace `buffalo_l`) | Pretrained, used without changes |
| Text reading (EasyOCR) | Pretrained, used without changes |

## Model results

<img src="assets/metrics.svg" alt="Validation metrics" width="100%">

| Model | Base | Epochs | Classes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| `card_detector.pt` | YOLOv8n | 40 | 8 (side + orientation) | 0.975 | 0.979 | 0.994 | 0.947 |
| `field_detector.pt` | YOLOv8n | 30 | 31 (text fields, photo, ...) | 0.901 | 0.951 | 0.974 | 0.761 |
| `digit_detector.pt` | YOLOv8s | 20 | 10 (digits 0-9) | 0.989 | 0.995 | 0.993 | 0.756 |

> These are **validation-split metrics saved at training time**, not an independent test set and not an
> end-to-end accuracy of the application. Full details, training settings and caveats are in the
> [model card](models/MODEL_CARD.md).

## REST API

<img src="assets/api.png" alt="Swagger UI decoding an invented national ID number" width="100%">

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service status and version |
| `POST` | `/v1/national-id/parse` | Decode and check a national number |
| `POST` | `/v1/cards/read` | Read a card image, optionally comparing a typed number |

```bash
pip install -r requirements.txt -r requirements-api.txt
uvicorn egyptian_id.api:app      # interactive docs at http://localhost:8000/docs
```

Images are processed in memory, with limits on file size and pixel count. The API has **no authentication or rate limiting**, so run it locally only. The face check is part of the desktop app, not the API.

## Engineering decisions

The interesting part of the project is not calling three libraries, it is the choices around them.

| Decision | Why |
|---|---|
| **Detect digits instead of OCR-ing the number** | A dedicated 10-class detector is easier to train and to validate than general OCR on small, dense digits; reading order comes from box x-positions (`geometry.digits_left_to_right`) |
| **Exact comparison of the entered number** | The first prototype compared text embeddings, which can call two different numbers "similar". Normalised digit equality plus a well-formedness check cannot |
| **Median over frames, minimum frame count** | One good or bad frame must not decide the result, and too few frames means "no decision" rather than a guess (`matching.decide_face_match`) |
| **BGR into InsightFace** | OpenCV's native order is BGR; the prototype passed RGB. Fixed, with the original threshold kept and flagged as uncalibrated |
| **Best-confidence card box** | The prototype used the first detection; the highest-confidence box is chosen now |
| **Class-agnostic NMS on digits** | One position on the card can only hold one digit |
| **Injectable pipeline in the API** | Routes are tested with a fake model |
| **Lazy imports** | `import egyptian_id` is instant and the logic tests run in a second without PyTorch (enforced by `tests/test_imports.py`) |
| **Portrait from the detected `photo` region** | Falls back to the whole card only when that region gives no face |
| **Pure functions for the decision logic** | `nid.py`, `geometry.py` and `matching.py` have no heavy dependencies, so they are fully unit-tested |

## Quick start

```bash
git clone https://github.com/Gerges-ML/egyptian-id-verification.git
cd egyptian-id-verification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # or: pip install -e .
```

The first run downloads the InsightFace and EasyOCR models, so it needs internet access once. The three
detector weights are already in `models/`. On Windows, `insightface` may need the Microsoft C++ Build Tools.

### Desktop app

```bash
python -m egyptian_id.gui        # or: egid-gui
```

Choose a photo of the card front, optionally type the national ID to compare, then start the camera
check. The app collects the similarity of every analysed frame for five seconds and decides on the median.

### Command line (no camera needed)

```bash
python -m egyptian_id.cli path/to/card.jpg --nid 29901010123453 --json     # or: egid ...
```

Output format (values below are **synthetic and only illustrate the fields**):

```json
{
  "card_found": true,
  "side": "front",
  "orientation": "up",
  "name": "<first name> <last name>",
  "national_id": "29901010123453",
  "national_id_well_formed": true,
  "birth_date": "1999-01-01",
  "gender": "male",
  "governorate": "Cairo",
  "portrait_found": true,
  "national_id_matches_entered": true
}
```

The exit code is `0` when the entered number matches the number read (or none was given) and `1` otherwise,
so it can be used in scripts.

### Configuration

| Variable | Meaning |
|---|---|
| `EGID_MODELS_DIR` | Folder with the three weights (default: `models/`) |
| `EGID_USE_GPU=1` | Use CUDA for EasyOCR and InsightFace |
| `EGID_CAMERA` | Camera index |

Thresholds live in `egyptian_id/config.py`. The face threshold is **0.35**, inherited from the first
prototype and **not calibrated**.

## Evaluation and demo tools

No end-to-end results are published yet. These tools run locally:

```bash
python -m scripts.evaluate samples/private/labels.csv   # aggregate accuracy, consented photos only
python -m scripts.make_demo samples/private/card.jpg    # GIF with no card pixels or values
python -m scripts.dataset_info path/to/dataset          # sources, licenses and image counts
```

## Project structure

```
egyptian_id/
  config.py       settings and environment variables
  nid.py          national-ID parsing and validation (pure Python)
  geometry.py     box and digit-ordering helpers
  matching.py     cosine similarity and the multi-frame face decision
  detectors.py    YOLOv8 card / field / digit detectors
  ocr.py          EasyOCR wrapper
  face.py         InsightFace wrapper
  pipeline.py     image -> name, number, portrait embedding
  api.py          REST API
  cli.py gui.py   entry points
models/           three .pt weights and MODEL_CARD.md
training/         presets and a script that replays the recorded training settings
tests/            unit tests (no model downloads needed)
scripts/          evaluation, demo and dataset tools
assets/           README graphics
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest
```

33 tests cover the ID-number logic, geometry helpers, the face-decision rule, the API, the scripts and the lazy-import guarantee.
They do not load the neural networks. CI runs the same commands on every push and pull request.

## Limitations

- **No liveness detection.** A printed photo or a video of the card holder can pass the face check.
- **Well-formed does not mean genuine.** The national-ID check validates structure and birth date, not authenticity; the check digit is not verified.
- Only the **front** of the card is supported; rotated, blurred, glared or covered cards degrade results.
- Only first name, last name and national number are read.
- The face threshold is **not calibrated**, and face recognition quality varies with lighting, pose, occlusion and between demographic groups.
- The end-to-end pipeline has **not been evaluated on a labelled test set**.

## Roadmap

Ideas for the next iterations, in the order I would do them:

1. Build a small labelled evaluation set (synthetic or consented cards) and report end-to-end accuracy.
2. Calibrate the face threshold with genuine/impostor pairs (ROC, equal error rate).
3. Add liveness / anti-spoofing before any claim about identity verification.
4. Record dataset sources and licenses in the model card.
5. Support the back of the card and export the detectors to ONNX for lighter deployment.

## Privacy

An ID card carries a national number and a photograph, and face embeddings are biometric data.
Everything runs locally and nothing is uploaded or stored by this code. Do not commit real ID images,
portraits or embeddings; `samples/private/` is git-ignored for that reason. Use your own card or a
synthetic one, and only test with people who have given consent. See also [SECURITY.md](SECURITY.md).

## License

Released under **AGPL-3.0** (see [LICENSE](LICENSE)), because the application depends on Ultralytics YOLOv8
and the trained weights carry that license. The InsightFace pretrained models are provided for
**non-commercial research use only**, so this project is not suitable for commercial use as it stands.
Check the licenses of the datasets listed in the model card before redistributing the weights.

## Credits

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) ·
[EasyOCR](https://github.com/JaidedAI/EasyOCR) ·
[InsightFace](https://github.com/deepinsight/insightface)

**Author:** Gerges Emad, AI Engineering student at October 6 University ·
[@Gerges-ML](https://github.com/Gerges-ML)
