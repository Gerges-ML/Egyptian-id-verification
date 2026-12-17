# Changelog

## 0.2.0

- Added scripts for end-to-end evaluation, a redacted demo GIF and dataset summaries.
- Added a REST API (FastAPI) with upload limits and EXIF orientation handling.
- Birth dates in the future are now rejected by the national-ID parser.
- The digit detector suppresses overlapping boxes across classes, so one position yields one digit.

## 0.1.1

- Fixed `pytest` failing with `ModuleNotFoundError: egyptian_id` when run directly (added `pythonpath` to the pytest config), which would have broken CI.
- Added package metadata, `egid` / `egid-gui` console scripts and a `dev` extra to `pyproject.toml`.
- New README with pipeline diagram, validation-metrics chart, engineering decisions and roadmap; added an Arabic README, `SECURITY.md` and a social preview image (`assets/social-preview.png`).

## 0.1.0

Restructured from the original prototype (`OCR_Egyptian_ID`) into a package. Notable changes:

- Models load lazily on first use (previously at import time) and EasyOCR runs on CPU unless
  `EGID_USE_GPU=1` (previously `gpu=True`, which failed or warned on machines without CUDA).
- National ID comparison is now an exact comparison of normalised digits. The prototype used a text-embedding
  similarity and the GUI multiplied an already-percent value by 100 again.
- National ID parsing added: well-formedness, birth date, gender, governorate.
- Face check uses the median similarity over the camera frames (minimum frame count) instead of the last frame.
- Images are passed to InsightFace in BGR, OpenCV's native order (the prototype passed RGB). The 0.35 threshold
  was kept unchanged and has not been re-calibrated.
- The card detector's best-confidence box is used (not the first), the back of the card is reported, and the
  portrait is taken from the detected `photo` region, falling back to the whole card.
- Removed unused dependencies (`sentence-transformers`, `scikit-learn`, `scipy`, `arabic-reshaper`, `python-bidi`).
- Removed committed `__pycache__`, the dev-container that pointed at a non-existent Streamlit app, and README
  claims the code does not implement (date of birth / address extraction, fraud detection).
- Weights renamed to `card_detector.pt`, `field_detector.pt`, `digit_detector.pt`; added a model card.
- Added tests, ruff configuration, CI, CLI, training presets and the AGPL-3.0 license.
