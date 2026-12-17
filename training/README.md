# Training

The three detectors were trained on Google Colab in August 2024 (see `models/MODEL_CARD.md` for the
exact recorded settings). `presets.json` stores those settings and `train.py` replays them:

```bash
pip install ultralytics
python training/train.py card  --data /path/to/National-ID-7/data.yaml
python training/train.py field --data /path/to/Egyptian-ID-Detectr-3/data.yaml
python training/train.py digit --data /path/to/arabic-numbers-2/data.yaml
```

Notes
- Datasets are not included. Their original sources and licenses are not recorded in the checkpoints.
- Results will not be bit-identical to the released weights (hardware, library versions, data export).
- The original Colab notebooks are not part of this repository.
