import json
from hashlib import sha256
from pathlib import Path


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _fingerprint(value):
    return sha256(_json(value)).hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as source:
        from hashlib import file_digest

        return file_digest(source, "sha256").hexdigest()
