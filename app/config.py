"""Shared configuration, including optional reverse-proxy subpath support.

BASE_PATH defaults to '/' (the domain root). Set BASE_PATH=/pet-tagger to serve
the whole UI and API under https://example.com/pet-tagger/ instead. The proxy may
either forward the full path or strip the prefix and send X-Forwarded-Prefix
(see PrefixMiddleware in main.py).
"""

import os


def normalize_base_path(raw: str) -> str:
    """Normalize BASE_PATH to '/' or '/segment/...' with no trailing slash."""
    path = raw.strip().rstrip("/")
    if not path:
        return "/"
    return path if path.startswith("/") else "/" + path


BASE_PATH = normalize_base_path(os.environ.get("BASE_PATH", "/"))


def url(path: str) -> str:
    """Prefix an app-relative URL (starting with '/') with BASE_PATH."""
    return ("" if BASE_PATH == "/" else BASE_PATH) + path


def base_prefix() -> str:
    """The literal prefix to inject into HTML/JS, '' for the root deployment."""
    return url("")
