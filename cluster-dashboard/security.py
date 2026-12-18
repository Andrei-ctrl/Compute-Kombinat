"""Explicit access policy for LAN dashboard exposure."""

from __future__ import annotations

import hmac
from http.cookies import SimpleCookie

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_host(host: str) -> bool:
    return str(host or "").strip().lower() in LOOPBACK_HOSTS


def validate_bind_configuration(host: str, token: str) -> None:
    if not is_loopback_host(host) and (
        not str(token or "").strip()
        or str(token).strip().lower() in {"change-me-before-start", "changeme"}
    ):
        raise ValueError("a dashboard auth token is required when binding outside loopback")


def validate_tls_configuration(host: str, certificate: str, private_key: str) -> None:
    """Require a complete TLS pair whenever the dashboard leaves loopback."""
    if is_loopback_host(host):
        return
    if not str(certificate or "").strip() or not str(private_key or "").strip():
        raise ValueError("TLS certificate and private key are required for LAN dashboard access")


def authorize_api_request(
    host: str,
    token: str,
    authorization: str | None,
    cookie_header: str | None = None,
) -> bool:
    if is_loopback_host(host):
        return True
    scheme, _, supplied = str(authorization or "").strip().partition(" ")
    if scheme.lower() == "bearer" and bool(supplied) and hmac.compare_digest(supplied.strip(), str(token)):
        return True
    cookies = SimpleCookie()
    try:
        cookies.load(str(cookie_header or ""))
    except Exception:  # noqa: BLE001
        return False
    session = cookies.get("compute_kombinat_session")
    return bool(session and hmac.compare_digest(session.value, str(token)))
