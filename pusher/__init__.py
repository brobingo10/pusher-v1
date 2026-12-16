"""Pusher LowK generation and fixed- or variable-cell harmonic verification."""

__version__ = "1.2.0"


def __getattr__(name):
    # The CLI sets BLAS and CUDA environment variables before importing torch.
    if name == "Config":
        from .runtime import Config

        return Config
    if name in ("generate", "evaluate", "verify"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
