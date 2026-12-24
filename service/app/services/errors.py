"""Ошибки бизнес-логики. В HTTP-коды их превращает app/main.py."""


class ServiceError(Exception):
    status_code = 400


class BadRequest(ServiceError):
    status_code = 400


class Forbidden(ServiceError):
    status_code = 403


class NotFound(ServiceError):
    status_code = 404
