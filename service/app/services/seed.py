"""Заполняет базу при запуске: администратор, модели и результаты исследования. Повторный запуск ничего не дублирует."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import hash_password, verify_password
from app.db.models import Experiment, Metric, ModelVersion, User, utc_now
from app.schemas.experiments import ExperimentParams, ExperimentSource, ExperimentStatus
from app.services.artifacts import Artifacts


def seed_admin(session: Session, settings: Settings) -> None:
    password = settings.admin_password.get_secret_value()
    user = session.scalar(select(User).where(User.username == settings.admin_username))
    if user is None:
        session.add(User(username=settings.admin_username, password_hash=hash_password(password)))
    elif not verify_password(password, user.password_hash):
        user.password_hash = hash_password(password)
    session.commit()


def seed_research(session: Session, artifacts: Artifacts) -> None:
    catalog = artifacts.catalog
    for model in catalog.models:
        session.merge(
            ModelVersion(
                id=model.id,
                name=model.name,
                horizon=model.horizon,
                target=model.target,
                algorithm=model.algorithm,
                trained_on=model.trained_on,
                description=model.description,
                can_predict=model.can_predict,
                alarm_threshold=model.alarm_threshold,
            )
        )
    session.flush()

    known = set(
        session.scalars(
            select(Experiment.name).where(
                Experiment.source == ExperimentSource.research,
                Experiment.dataset_version == catalog.dataset_version,
            )
        )
    )
    for result in catalog.research:
        if result.name in known:
            continue
        session.add(
            Experiment(
                name=result.name,
                model_id=result.model_id,
                source=ExperimentSource.research,
                status=ExperimentStatus.done,
                dataset_version=catalog.dataset_version,
                params=ExperimentParams().model_dump(mode="json"),
                note=result.note,
                finished_at=utc_now(),
                metrics=[Metric(**metric.model_dump(mode="json")) for metric in result.metrics],
            )
        )
    session.commit()
