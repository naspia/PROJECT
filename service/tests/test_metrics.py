import numpy as np
import pytest

from app.services.metrics import alarm_quality, average_precision, roc_auc

LABELS = np.array([0, 0, 1, 1])
SCORES = np.array([0.1, 0.4, 0.35, 0.8])


def test_known_values():
    assert average_precision(LABELS, SCORES) == pytest.approx(0.8333333)
    assert roc_auc(LABELS, SCORES) == pytest.approx(0.75)


def test_equal_scores_give_base_rate():
    assert average_precision(LABELS, np.zeros(4)) == pytest.approx(0.5)
    assert roc_auc(LABELS, np.zeros(4)) == pytest.approx(0.5)


def test_alarm_quality():
    assert alarm_quality(LABELS, SCORES, 0.25) == (1.0, 0.5)


def test_unsigned_scores_are_ranked_like_floats():
    """Сохранённые прогнозы — uint16. Самый низкий балл 0 не должен оказаться первым."""
    unsigned = np.array([0, 400, 350, 65535], dtype=np.uint16)
    assert average_precision(LABELS, unsigned) == pytest.approx(average_precision(LABELS, unsigned.astype(float)))
    assert alarm_quality(LABELS, unsigned, 0.25) == (1.0, 0.5)
