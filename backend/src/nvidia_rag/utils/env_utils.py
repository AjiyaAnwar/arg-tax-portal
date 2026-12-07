"""Safe environment variable parsing utilities."""

import os


def get_env_str(key: str, default: str = "") -> str:
    """Read an env var, stripping inline comments, whitespace, and surrounding quotes."""
    raw = os.getenv(key)
    if raw is None:
        return default
    # Strip inline comment (preceded by whitespace or standalone)
    if " #" in raw:
        raw = raw.split(" #", 1)[0]
    elif "\t#" in raw:
        raw = raw.split("\t#", 1)[0]
    cleaned = raw.strip()
    if len(cleaned) >= 2 and (
        (cleaned.startswith('"') and cleaned.endswith('"'))
        or (cleaned.startswith("'") and cleaned.endswith("'"))
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned if cleaned != "" else default


def get_env_int(key: str, default: int) -> int:
    """Safely parse an integer environment variable, ignoring inline comments."""
    val = get_env_str(key, "")
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def get_env_float(key: str, default: float) -> float:
    """Safely parse a float environment variable, ignoring inline comments."""
    val = get_env_str(key, "")
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def get_env_bool(key: str, default: bool = False) -> bool:
    """Safely parse a boolean environment variable."""
    val = get_env_str(key, "").lower()
    if not val:
        return default
    if val in {"true", "1", "yes", "on"}:
        return True
    if val in {"false", "0", "no", "off"}:
        return False
    return default
