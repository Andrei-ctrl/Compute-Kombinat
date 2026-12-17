"""Explicit access policy for LAN dashboard exposure."""

from __future__ import annotations

import hmac

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_host(host: str) -> bool:
    return str(host or "").strip().lower() in LOOPBACK_HOSTS


def validate_bind_configuration(host: str, token: str) -> None:
    if not is_loopback_host(host) and not str(token or ""):
        raise ValueError("a dashboard auth token is required when binding outside loopback")


def authorize_api_request(host: str, token: str, authorization: str | None) -> bool:
    if is_loopback_host(host):
        return True
    scheme, _, supplied = str(authorization or "").partition(" ")
    return scheme.lower() == "bearer" and bool(supplied) and hmac.compare_digest(supplied, str(token))
