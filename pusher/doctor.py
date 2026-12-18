"""Installation diagnostics that can run even when scientific imports fail."""

import os
import platform
import sys
from importlib import import_module, metadata

from . import __version__, weights
from .artifacts import sha


def diagnose(device, tace, *, download=False, offline=False):
    checks = []

    def record(name, status, detail):
        checks.append(dict(name=name, status=status, detail=str(detail)))

    def probe(name, inspect):
        try:
            record(name, "ok", inspect())
        except Exception as error:
            record(name, "error", str(error) or type(error).__name__)

    supported = sys.version_info[:2] == (3, 12)
    record("Python", "ok" if supported else "error", f"{platform.python_version()} · {sys.executable}")

    def dependencies():
        from packaging.requirements import Requirement

        issues = []
        for raw in metadata.requires("pusher-crystals") or []:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                found = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                issues.append(f"{requirement.name} missing")
            else:
                if found not in requirement.specifier:
                    issues.append(f"{requirement.name} {found} (need {requirement.specifier})")
        if issues:
            raise RuntimeError(", ".join(issues) + ". Reinstall with python -m pip install .")
        return f"pusher-crystals {__version__} · dependency versions match"

    probe("Installation", dependencies)
    for name, module in (
        ("Rich", "rich"),
        ("rich-argparse", "rich_argparse"),
        ("ASE", "ase"),
        ("spglib", "spglib"),
        ("Phonopy", "phonopy"),
        ("pymatgen-core", "pymatgen.core.structure_matcher"),
        ("Matplotlib", "matplotlib.backends.backend_agg"),
        ("torch", "torch"),
        ("TACE", "tace.interface.ase"),
    ):

        def inspect(name=name, module=module):
            import_module(module)
            return metadata.version(name)

        probe(name, inspect)

    def accelerator():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU. Check the driver or allocation, or use doctor --device cpu.")
        count = torch.cuda.device_count()
        selected = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
        if selected >= count:
            raise ValueError(f"GPU {selected} unavailable. Choose 0 through {count - 1}.")
        torch.empty(1, device=f"cuda:{selected}")
        names = [f"{i} {torch.cuda.get_device_name(i)}" for i in range(count)]
        return f"CUDA {torch.version.cuda} · using cuda:{selected} · " + ", ".join(names)

    def extension():
        import openequivariance as oeq

        if not getattr(oeq, "BUILT_EXTENSION", False):
            raise RuntimeError(getattr(oeq, "BUILT_EXTENSION_ERROR", None) or "Extension disabled")
        return oeq.__version__

    if device == "cpu":
        record("Device", "info", "CPU sampling of screened parents and replay only")
    else:
        probe("Device", accelerator)
        probe("OpenEquivariance", extension)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        record("CUDA_VISIBLE_DEVICES", "info", os.environ["CUDA_VISIBLE_DEVICES"] or "(empty)")

    def selector():
        from .runtime import DEFAULT_SELECTOR, SELECTOR_SHA

        if sha(DEFAULT_SELECTOR) != SELECTOR_SHA:
            raise ValueError("Portfolio SHA-256 mismatch. Reinstall Pusher.")
        return f"SHA-256 verified · {DEFAULT_SELECTOR.name}"

    probe("Portfolio", selector)
    path = weights.tace_path(tace)
    if download or path.exists() or tace or os.getenv("TACE_CHECKPOINT") or offline or weights.offline():

        def foundation():
            return f"SHA-256 verified · {weights.ensure(tace, download=download and not offline)}"

        probe("TACE-OAM-L", foundation)
    else:
        parent = next(p for p in path.absolute().parents if p.exists())
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            record("TACE-OAM-L", "error", f"Cannot write to {parent}. Set PUSHER_CACHE_DIR.")
        else:
            record("TACE-OAM-L", "info", f"Will download 318 MiB on first use to {path}")
    return dict(version=__version__, ok=all(c["status"] != "error" for c in checks), checks=checks)
