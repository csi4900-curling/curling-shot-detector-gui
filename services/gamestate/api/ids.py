"""Video ids, by the rule the GUI shares with every backend (apps/gui/MODES_API.md)."""
import re


def base_id(name):
    """The file name without its extension, runs of other characters than A-Z a-z 0-9 _ - as `_`."""
    leaf = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem = re.sub(r"\.[^.]+$", "", leaf)  # as the GUI pages do
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:60]
    return clean or "video"


def unique_id(name, taken):
    """base_id(name), with _2, _3, ... appended while it is taken (ignoring case)."""
    lowered = {t.lower() for t in taken}
    base = base_id(name)
    if base.lower() not in lowered:
        return base
    n = 2
    while f"{base}_{n}".lower() in lowered:
        n += 1
    return f"{base}_{n}"
