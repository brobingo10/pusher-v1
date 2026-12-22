"""Atomic evidence files and immutable run identities."""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def serialize(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
        try:
            writer(f)
            f.close()
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)


def copy_input(source, dest):
    """Stream large spectra to an atomic file. The caller checks the stored digest."""
    if not dest.exists():
        with source.open("rb") as stream:
            serialize(dest, lambda f: shutil.copyfileobj(stream, f))


def save(path, obj):
    serialize(path, lambda f: f.write(_json_bytes(obj)))


def load(path):
    return json.loads(Path(path).read_bytes())


def bind(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Changed inputs at {path}. Use a fresh output directory.")
    else:
        save(path, value)


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another Pusher process owns {folder}") from e
        yield
