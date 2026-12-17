import numpy as np
import pytest

from egyptian_id.matching import cosine_similarity, decide_face_match


def test_cosine_similarity_basics():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, np.array([0.0, 2.0])) == pytest.approx(0.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)


def test_cosine_similarity_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(3), np.ones(3))


def test_decision_uses_median_not_a_single_frame():
    sims = [0.1, 0.1, 0.1, 0.9, 0.1, 0.1]  # one lucky frame must not decide
    decision = decide_face_match(sims, threshold=0.35, min_frames=5)
    assert not decision.matched
    assert decision.similarity == pytest.approx(0.1)


def test_decision_matches_when_median_reaches_threshold():
    decision = decide_face_match([0.4, 0.5, 0.45, 0.2, 0.6], threshold=0.35, min_frames=5)
    assert decision.matched and decision.frames_used == 5


def test_decision_refuses_with_too_few_frames():
    decision = decide_face_match([0.9, 0.9], threshold=0.35, min_frames=5)
    assert not decision.matched and decision.similarity is None
