"""Файлы исследования: каталог моделей, готовые примеры часов и сохранённые прогнозы на 2022–2026 годы."""

import gzip
import json
from datetime import UTC, datetime
from functools import cached_property, lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, ConfigDict

from app.core.config import get_settings
from app.schemas.common import Horizon, MetricName, Split, Target
from app.schemas.experiments import MetricOut


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


class BoosterFile(BaseModel):
    """Файл одной модели LightGBM и номера её столбцов в общем наборе признаков (None — берутся все)."""

    file: str
    columns: list[int] | None = None


class CatalogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    id: str
    name: str
    horizon: Horizon
    target: Target
    algorithm: str
    trained_on: str
    description: str
    feature_set: str | None = None
    boosters: list[BoosterFile] = []
    alarm_threshold: float | None = None
    has_scores: bool = False

    @property
    def can_predict(self) -> bool:
        return bool(self.boosters) and self.feature_set is not None and self.alarm_threshold is not None


class ResearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    name: str
    model_id: str
    note: str | None = None
    metrics: list[MetricOut]


class Catalog(BaseModel):
    dataset_version: str
    models: list[CatalogModel]
    research: list[ResearchResult]
    features: dict[str, str]


class Examples:
    """Реальные зона-часы 2022–2026 годов с готовыми признаками. Наборы признаков у моделей разные."""

    def __init__(self, path: Path) -> None:
        self._data = _read_npz(path)
        self.zones: list[str] = self._data["zones"].tolist()
        self.episodes: list[str] = self._data["episodes"].tolist()
        self.epoch_hour = self._data["hour"].astype(np.int64)
        self.zone_index = self._data["zone"].astype(np.int64)
        self.episode_index = self._data["episode"].astype(np.int64)
        self.anomaly = {Target.month: self._data["y_month"], Target.year: self._data["y_year"]}
        self._row = {
            (int(hour), int(zone)): row
            for row, (hour, zone) in enumerate(zip(self.epoch_hour, self.zone_index, strict=True))
        }

    def __len__(self) -> int:
        return len(self.epoch_hour)

    def find(self, zone: str, hour: datetime) -> int | None:
        if zone not in self.zones:
            return None
        return self._row.get((int(hour.timestamp()) // 3600, self.zones.index(zone)))

    def hour_at(self, row: int) -> datetime:
        return datetime.fromtimestamp(int(self.epoch_hour[row]) * 3600, tz=UTC)

    def feature_names(self, feature_set: str) -> list[str]:
        return self._data[f"names_{feature_set}"].tolist()

    def features(self, feature_set: str, row: int) -> np.ndarray:
        return self._data[f"x_{feature_set}"][row].astype(np.float64)

    def expected(self, model_id: str) -> np.ndarray:
        """Прогнозы, посчитанные в исследовании. Нужны, чтобы сверить с ними сервис."""
        return self._data[f"expected_{model_id}"]


class SavedScores:
    """Прогнозы всех моделей на полном тесте: 1,76 млн зона-часов. У каждой модели свой файл."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._scores: dict[str, np.ndarray] = {}
        self._data = _read_npz(directory / "common.npz")
        self.zones: list[str] = self._data["zones"].tolist()
        self.zone_index = self._data["zone"]
        self.region = self._data["region"]
        self.year = self._data["year"]

    def labels(self, target: Target) -> np.ndarray:
        """1 — аномалия, 0 — обычный час, −1 — порога для зоны ещё нет."""
        return self._data[f"y_{target}"]

    def calm(self, target: Target) -> np.ndarray:
        """Часы, перед которыми аномалии не было: только в них возможно начало эпизода."""
        return self._data[f"calm_{target}"]

    def scores(self, model_id: str) -> np.ndarray:
        if model_id not in self._scores:
            self._scores[model_id] = _read_npz(self._directory / f"{model_id}.npz")["score"]
        return self._scores[model_id]


class Artifacts:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.catalog = Catalog.model_validate(json.loads((directory / "catalog.json").read_text("utf-8")))
        self.models = {model.id: model for model in self.catalog.models}
        self._boosters: dict[str, list[lgb.Booster]] = {}

    @cached_property
    def examples(self) -> Examples:
        return Examples(self.directory / "examples.npz")

    @cached_property
    def saved_scores(self) -> SavedScores:
        return SavedScores(self.directory / "scores")

    def feature_positions(self, model: CatalogModel) -> dict[str, int]:
        """Признаки, которые модель действительно использует, и их номера в общем наборе."""
        names = self.examples.feature_names(model.feature_set)
        if any(item.columns is None for item in model.boosters):
            return {name: position for position, name in enumerate(names)}
        used = sorted({position for item in model.boosters for position in item.columns})
        return {names[position]: position for position in used}

    def boosters(self, model_id: str) -> list[lgb.Booster]:
        if model_id not in self._boosters:
            self._boosters[model_id] = [
                lgb.Booster(model_str=gzip.decompress((self.directory / item.file).read_bytes()).decode("utf-8"))
                for item in self.models[model_id].boosters
            ]
        return self._boosters[model_id]

    def load_all(self) -> None:
        """Читает все файлы заранее, при запуске сервиса, чтобы первый запрос не ждал."""
        _ = self.examples
        for model in self.catalog.models:
            if model.has_scores:
                self.saved_scores.scores(model.id)
            if model.can_predict:
                self.boosters(model.id)

    def predict(self, model_id: str, features: np.ndarray) -> float:
        """Вероятность аномалии: среднее по моделям, из которых собран ансамбль."""
        probabilities = []
        for item, booster in zip(self.models[model_id].boosters, self.boosters(model_id), strict=True):
            row = features if item.columns is None else features[item.columns]
            probabilities.append(booster.predict(row.reshape(1, -1), num_threads=1)[0])
        return float(np.mean(probabilities))


@lru_cache
def get_artifacts() -> Artifacts:
    return Artifacts(get_settings().artifacts_dir)


__all__ = ["Artifacts", "Catalog", "CatalogModel", "MetricName", "ResearchResult", "Split", "get_artifacts"]
