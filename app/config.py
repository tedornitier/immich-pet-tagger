"""BASE_PATH configuration for reverse-proxy subpaths."""

import os


def normalize_base_path(raw: str) -> str:
    """Normalize BASE_PATH to '/' or '/prefix' with no trailing slash."""
    path = raw.strip().rstrip("/")
    if not path:
        return "/"
    return path if path.startswith("/") else "/" + path


BASE_PATH = normalize_base_path(os.environ.get("BASE_PATH", "/"))


def url(path: str) -> str:
    """Prefix an app URL with BASE_PATH."""
    return ("" if BASE_PATH == "/" else BASE_PATH) + path


def base_prefix() -> str:
    """Literal prefix for HTML/JS ('' at the root)."""
    return url("")
