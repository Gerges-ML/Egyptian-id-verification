"""The package must import without the heavy ML dependencies installed."""

import importlib
import sys


def test_core_modules_import_without_heavy_dependencies():
    for name in ("egyptian_id", "egyptian_id.config", "egyptian_id.nid", "egyptian_id.geometry"):
        importlib.import_module(name)
    for heavy in ("ultralytics", "easyocr", "insightface", "torch"):
        assert heavy not in sys.modules, f"{heavy} was imported eagerly"
