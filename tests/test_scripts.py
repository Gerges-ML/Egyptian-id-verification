from types import SimpleNamespace

import pytest

from scripts import dataset_info, evaluate, make_demo

NID = "29901010123453"  # invented
HEADER = "image,national_id,first_name,last_name,consent\n"


class FakePipeline:
    def analyze_card(self, image):
        reading = SimpleNamespace(
            card_found=True, national_id=NID[:-1] + "4", first_name="ab", last_name="cd"
        )
        return SimpleNamespace(reading=reading)


def test_edit_distance_and_interval():
    assert evaluate.edit_distance("kitten", "sitting") == 3
    low, high = evaluate.wilson_interval(10, 10)
    assert 0.7 < low < 0.75 and high == pytest.approx(1.0)


def test_evaluation_reports_totals(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(HEADER + f"a.jpg,{NID},ab,ce,yes\n", encoding="utf-8")
    result = evaluate.evaluate(
        evaluate.load_labels(path), tmp_path, FakePipeline(), lambda p: object()
    )
    assert result["national_id_exact"] == 0
    assert result["digit_error_rate"] == pytest.approx(1 / 14)
    assert result["last_name_cer"] == pytest.approx(0.5)
    assert NID not in evaluate.to_markdown(result)


def test_rows_without_consent_are_refused(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(HEADER + f"a.jpg,{NID},ab,cd,no\n", encoding="utf-8")
    with pytest.raises(ValueError, match="consent"):
        evaluate.load_labels(path)


def test_demo_frames_show_only_known_fields():
    boxes = {"nid": (10, 10, 90, 30), "address": (10, 40, 90, 60)}
    frames = make_demo.render((100, 70), boxes, {"nid": 0.9, "address": 0.8})
    assert len(frames) == 3 and frames[0].width == make_demo.WIDTH


def test_dataset_row(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "images" / "a.jpg").touch()
    (tmp_path / "data.yaml").write_text("roboflow:\n  license: CC BY 4.0\n")
    assert "| not recorded | CC BY 4.0 | 1 | 0 | 0 |" in dataset_info.describe(tmp_path)
