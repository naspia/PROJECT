"""Метрики для редких событий. Только numpy, чтобы не тянуть в образ лишние библиотеки."""

import numpy as np


def _ranking(scores: np.ndarray) -> np.ndarray:
    """Номера часов от самого рискованного к самому спокойному.

    Прогнозы хранятся беззнаковыми целыми. Без перевода в float смена знака превратила бы 65535 в 1, а 0 остался бы 0.
    """
    return np.argsort(-scores.astype(np.float64), kind="stable")


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """PR-AUC: средняя точность. Одинаковые баллы считаются одной точкой, как в scikit-learn."""
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = _ranking(scores)
    ranked_scores, hits = scores[order], np.cumsum(labels[order], dtype=np.int64)
    last_of_ties = np.append(np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]), len(scores) - 1)
    precision = hits[last_of_ties] / (last_of_ties + 1)
    recall = hits[last_of_ties] / positives
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Вероятность, что аномальный час получит балл выше обычного."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    mean_rank = np.cumsum(counts) - (counts - 1) / 2
    rank_sum = float(mean_rank[inverse][labels.astype(bool)].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def alarm_quality(labels: np.ndarray, scores: np.ndarray, share: float) -> tuple[float, float]:
    """Точность и полнота, если тревога поднимается в доле `share` самых рискованных часов."""
    size = max(1, int(share * len(scores)))
    alarmed = _ranking(scores)[:size]
    hits = float(labels[alarmed].sum())
    positives = float(labels.sum())
    return hits / size, hits / positives if positives else float("nan")


def evaluate(labels: np.ndarray, scores: np.ndarray, alarm_share: float) -> dict[str, float]:
    base_rate = float(labels.mean())
    pr_auc = average_precision(labels, scores)
    precision, recall = alarm_quality(labels, scores, alarm_share)
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc(labels, scores),
        "base_rate": base_rate,
        "lift": pr_auc / base_rate if base_rate else float("nan"),
        "precision": precision,
        "recall": recall,
    }
