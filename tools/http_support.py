"""HTTPS support shared by dashboard-facing command-line tools."""

from __future__ import annotations

import os
import ssl
from urllib.parse import urlsplit


def dashboard_ssl_context(url: str):
    """Return an explicit CA context for a private HTTPS dashboard."""
    if urlsplit(str(url)).scheme.lower() != "https":
        return None
    cafile = (
        os.environ.get("COMPUTE_KOMBINAT_CA_CERT", "").strip()
        or os.environ.get("DASHBOARD_CA_CERT", "").strip()
    )
    if cafile:
        return ssl.create_default_context(cafile=cafile)
    if os.environ.get("COMPUTE_KOMBINAT_TLS_INSECURE", "").strip().lower() in {"1", "true", "yes"}:
        return ssl._create_unverified_context()
    return None
