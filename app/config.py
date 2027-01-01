"""Shared configuration, including optional reverse-proxy subpath support.

Set BASE_PATH=/pet-tagger to serve the whole UI and API under
https://example.com/pet-tagger/ instead of at the domain root. The proxy may
either forward the full path or strip the prefix and send X-Forwarded-Prefix
(see PrefixMiddleware in main.py). With BASE_PATH unset, every URL stays
exactly as before.
"""

import os


def normalize_base_path(raw: str) -> str:
    """Normalize BASE_PATH to '' or '/segment/...' with no trailing slash."""
    path = raw.strip().rstrip("/")
    if not path or path == "/":
        return ""
    if not path.startswith("/"):
        path = "/" + path
    return path


BASE_PATH = normalize_base_path(os.environ.get("BASE_PATH", ""))


def url(path: str) -> str:
    """Prefix an app-relative URL (starting with '/') with BASE_PATH."""
    return BASE_PATH + path
