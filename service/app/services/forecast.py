"""Прогноз выбранной модели для готового зона-часа и история таких прогнозов."""

import math
import time
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import Select, delete, func, select
from sqlalchemy.orm import Session

from app.db.models import Prediction
from app.schemas.forecast import ExampleOut, FeatureOut, ForwardRequest
from app.services.artifacts import Artifacts, CatalogModel
from app.services.errors import BadRequest, NotFound


class ForecastService:
    def __init__(self, session: Session, artifacts: Artifacts) -> None:
        self.session = session
        self.artifacts = artifacts

    def _model(self, model_id: str) -> CatalogModel:
        model = self.artifacts.models.get(model_id)
        if model is None:
            raise NotFound(f"Модель {model_id} не найдена. Список моделей — GET /models")
        return model

    def forward(self, request: ForwardRequest) -> Prediction:
        started = time.perf_counter()
        model = self._model(request.model_id)
        if not model.can_predict:
            raise BadRequest(f"У модели {model.id} сохранены только результаты, прогноз она не считает")
        examples = self.artifacts.examples
        row = examples.find(request.zone, request.hour)
        if row is None:
            raise NotFound(
                f"Для зоны {request.zone} и часа {request.hour:%Y-%m-%d %H:%M} UTC нет данных. См. GET /examples"
            )

        features = examples.features(model.feature_set, row)
        positions = self.artifacts.feature_positions(model)
        changes = []
        for change in request.changes:
            if change.feature not in positions:
                raise BadRequest(f"У модели {model.id} нет признака {change.feature}")
            before = float(features[positions[change.feature]])
            features[positions[change.feature]] = change.value
            changes.append(change.model_dump() | {"before": None if math.isnan(before) else before})

        probability = self.artifacts.predict(model.id, features)
        prediction = Prediction(
            model_id=model.id,
            zone=request.zone,
            hour=request.hour,
            probability=probability,
            alarm_threshold=model.alarm_threshold,
            alarm=probability >= model.alarm_threshold,
            actual_anomaly=bool(examples.anomaly[model.target][row]),
            changes=changes,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        self.session.add(prediction)
        self.session.commit()
        return prediction

    def history(
        self,
        *,
        model_id: str | None,
        zone: str | None,
        alarm: bool | None,
        created_from: datetime | None,
        created_to: datetime | None,
        limit: int,
        offset: int,
    ) -> tuple[int, Sequence[Prediction]]:
        query: Select[tuple[Prediction]] = select(Prediction)
        if model_id is not None:
            query = query.where(Prediction.model_id == model_id)
        if zone is not None:
            query = query.where(Prediction.zone == zone)
        if alarm is not None:
            query = query.where(Prediction.alarm.is_(alarm))
        if created_from is not None:
            query = query.where(Prediction.created_at >= created_from)
        if created_to is not None:
            query = query.where(Prediction.created_at < created_to)
        total = self.session.scalar(select(func.count()).select_from(query.subquery())) or 0
        page = query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(limit).offset(offset)
        return total, self.session.scalars(page).all()

    def clear_history(self, *, created_to: datetime | None) -> int:
        statement = delete(Prediction)
        if created_to is not None:
            statement = statement.where(Prediction.created_at < created_to)
        deleted = self.session.execute(statement).rowcount
        self.session.commit()
        return deleted

    def examples(
        self, *, zone: str | None, episode: str | None, only_anomalies: bool, limit: int, offset: int
    ) -> tuple[int, list[ExampleOut]]:
        data = self.artifacts.examples
        rows = [
            row
            for row in range(len(data))
            if (zone is None or data.zones[data.zone_index[row]] == zone)
            and (episode is None or data.episodes[data.episode_index[row]] == episode)
            and (not only_anomalies or data.anomaly["month"][row] or data.anomaly["year"][row])
        ]
        page = [
            ExampleOut(
                zone=data.zones[data.zone_index[row]],
                hour=data.hour_at(row),
                episode=data.episodes[data.episode_index[row]],
                anomaly_month=bool(data.anomaly["month"][row]),
                anomaly_year=bool(data.anomaly["year"][row]),
            )
            for row in rows[offset : offset + limit]
        ]
        return len(rows), page

    def features(self, model_id: str) -> list[FeatureOut]:
        model = self._model(model_id)
        if not model.can_predict:
            raise BadRequest(f"У модели {model.id} сохранены только результаты, списка признаков нет")
        descriptions = self.artifacts.catalog.features
        return [
            FeatureOut(name=name, description=descriptions[name]) for name in self.artifacts.feature_positions(model)
        ]
