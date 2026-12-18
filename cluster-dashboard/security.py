"""Explicit access policy for LAN dashboard exposure."""

from __future__ import annotations

import hmac
import ipaddress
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
    client_ip: str | None = None,
    trusted_networks: str = "",
) -> bool:
    if is_loopback_host(host):
        return True
    # A local updater/health checker talks to a non-loopback listener through
    # 127.0.0.1. Treat that peer as local without requiring a bearer token;
    # LAN and Tailscale clients still follow the CIDR/token policy below.
    if client_ip and is_loopback_host(client_ip):
        return True
    if client_ip and is_trusted_network(client_ip, trusted_networks):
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


def is_trusted_network(client_ip: str, networks: str) -> bool:
    """Return true only when the peer address belongs to configured CIDRs."""
    try:
        address = ipaddress.ip_address(str(client_ip).strip())
    except ValueError:
        return False
    for raw in str(networks or "").split(","):
        try:
            if address in ipaddress.ip_network(raw.strip(), strict=False):
                return True
        except ValueError:
            continue
    return False
