"""Locate and atomically install the pinned external TACE foundation weights."""

import fcntl
import hashlib
import math
import os
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from pusher_model import TACE_SHA256

from .artifacts import serialize, sha
from .progress import log, task

NAME = "TACE-OAM-L.pt"
URL = (
    "https://huggingface.co/xvzemin/tace-foundations/resolve/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9/" + NAME
)
SIZE = 333096435


def offline():
    return os.getenv("PUSHER_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def cache_path():
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(os.getenv("PUSHER_CACHE_DIR") or root / "pusher").expanduser() / NAME


def tace_path(explicit=None):
    path = explicit or os.getenv("TACE_CHECKPOINT")
    if path:
        return Path(path).expanduser()
    local = Path("models") / NAME
    if not os.getenv("PUSHER_CACHE_DIR") and local.is_file():
        return local
    return cache_path()


def check(path):
    if not path.is_file():
        raise FileNotFoundError(f"No TACE weights at {path}. Check --tace or TACE_CHECKPOINT.")
    if sha(path) != TACE_SHA256:
        raise ValueError(
            f"TACE SHA-256 mismatch at {path}. Move the file aside and run 'pusher doctor --download', "
            "or set --tace to the pinned TACE-OAM-L.pt."
        )
    return path


def _download(stream):
    digest = hashlib.sha256()
    with (
        urlopen(URL, timeout=45) as response,
        task("Downloading TACE-OAM-L (MiB)", math.ceil(SIZE / 2**20)) as advance,
    ):
        while block := response.read(2**20):
            if stream.tell() + len(block) > SIZE:
                raise ValueError("TACE download exceeds the pinned file size")
            stream.write(block)
            digest.update(block)
            advance()
    if digest.hexdigest() != TACE_SHA256:
        raise ValueError("TACE download failed SHA-256 verification. Check the network or supply --tace.")


def ensure(explicit=None, *, download=True):
    """Never replace a user-specified path or a mismatching file."""
    path = tace_path(explicit)
    if explicit or os.getenv("TACE_CHECKPOINT") or path.exists() or path.is_symlink():
        return check(path)
    if not download or offline():
        raise FileNotFoundError(
            f"No cached TACE weights at {path}. Run 'pusher doctor --download' on a connected node "
            "or supply --tace /path/to/TACE-OAM-L.pt."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() or path.is_symlink():
            return check(path)
        for attempt in range(3):
            try:
                serialize(path, _download)
                return path
            except (OSError, HTTPException) as exc:
                if attempt == 2:
                    raise RuntimeError(
                        f"Could not download TACE-OAM-L to {path} ({exc}). "
                        "Check network and cache access, or supply --tace /path/to/TACE-OAM-L.pt."
                    ) from exc
                log("TACE download interrupted. Retrying…")
                time.sleep(2**attempt)
