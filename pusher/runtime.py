"""Resolve the inference recipe and lazily load only its required models."""

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import torch

from pusher_model.budget import VRAM_FRACTION
from pusher_model.inference import WEIGHTS_SHA256, flow_numerics, load_flow, load_snapshot_flow
from pusher_model.joint_flow import JOINT_FORMAT, JointFlow
from pusher_model.tace_encoder import TACE_SHA256
from pusher_selector.sample import DEFAULT, load_selector
from pusher_selector.schedule import STRATEGIES

from . import __version__, memory
from .artifacts import sha
from .budget import FORCE_FACTOR, resolve
from .physics import PROTOCOL, calculator
from .progress import task
from .weights import ensure
from .weights import tace_path as tace_path

JOINT = DEFAULT / "pusher-tace-joint.pt"
DEFAULT_SELECTOR = DEFAULT / "pusher-selector.json"
JOINT_SHA = "c98bcb37a7d3b4371b74c8127a0297b4c609d40f850d87760d428402a809f8a7"
SELECTOR_SHA = "78d3d18a3f3e0fcbbbc78baa077c40dd6fecf872563f9eb5fa83d2a2768a3ae2"
VARIABLE_JOINT = DEFAULT / "pusher-tace-joint-vc.pt"
VARIABLE_SELECTOR = DEFAULT / "pusher-selector-vc.json"
VARIABLE_JOINT_SHA = "3ac7515126e2b643eaff826b85c9d81fd6e8a5ea6972784d2298f6cde20eaa83"
VARIABLE_SELECTOR_SHA = "5304d2b4499ab3bb4e5bac4c66f14351a3c5f7b6f468d944e459d5d97db793bb"


@dataclass(frozen=True)
class Config:
    samples: int = 4
    seed: int | None = None
    max_sites: int | str = "auto"
    strategy: str | None = None
    temperature: float = 1.0
    diversity: float = 1.0
    generator: str = "lowk"
    checkpoint: Path | None = None
    selector: Path | None = None
    tace: Path | None = None
    device: str = "auto"
    threads: int = 2
    cell: str = "variable"
    parent_id: str | None = None
    offline: bool = False
    parent_copies: int | None = None
    max_force_sites: int | None = None
    vram_fraction: float = VRAM_FRACTION

    def __post_init__(self):
        if self.cell not in ("fixed", "variable"):
            raise ValueError("Expected fixed or variable daughter cell")
        lowk = self.generator == "lowk"
        if self.seed is None:
            object.__setattr__(self, "seed", 29 if lowk else 13)
        if self.parent_id is not None and (not isinstance(self.parent_id, str) or not self.parent_id.strip()):
            raise ValueError("Expected a nonempty study parent ID")
        if lowk:
            if self.cell != "variable" or self.strategy not in (None, "portfolio"):
                raise ValueError(
                    "LowK requires Portfolio and variable-cell relaxation. Use --generator flow for legacy runs."
                )
            if self.checkpoint is not None:
                raise ValueError("LowK uses no flow checkpoint. Use --generator flow to load one.")
            object.__setattr__(self, "strategy", "portfolio")
            if self.selector is None:
                object.__setattr__(self, "selector", DEFAULT_SELECTOR)
        else:
            if self.checkpoint is None:
                object.__setattr__(self, "checkpoint", VARIABLE_JOINT if self.cell == "variable" else JOINT)
            if self.selector is None and self.cell == "variable" and self.strategy != "unlearned":
                object.__setattr__(self, "selector", VARIABLE_SELECTOR)
        if not all(type(x) is int and x >= 1 for x in (self.samples, self.threads)) or (
            self.parent_copies is not None and (type(self.parent_copies) is not int or self.parent_copies < 1)
        ):
            raise ValueError("Expected positive integral samples, threads and parent copies")
        if self.max_sites != "auto" and (type(self.max_sites) is not int or self.max_sites < 1):
            raise ValueError("Use auto or a positive integer for --max-sites")
        if self.max_force_sites is not None and (
            type(self.max_force_sites) is not int or self.max_force_sites < FORCE_FACTOR
        ):
            raise ValueError(f"Use an integer of at least {FORCE_FACTOR} for --max-force-sites")
        if type(self.vram_fraction) not in (int, float) or not 0 < self.vram_fraction <= 1:
            raise ValueError("--vram-fraction must be in (0, 1]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Seed must be an unsigned 64-bit integer")
        if (self.strategy is not None and self.strategy not in STRATEGIES) or self.generator not in (
            "lowk",
            "flow",
            "source",
            "fixed",
        ):
            raise ValueError("Unknown selector strategy or coefficient generator")
        if not (0 < self.temperature < math.inf and 0 <= self.diversity < math.inf):
            raise ValueError("Use finite positive temperature and nonnegative diversity")

    def budget(self, parent_sites, *, resources=None):
        return resolve(
            parent_sites,
            self.max_sites,
            self.parent_copies,
            self.max_force_sites,
            resources=resources,
            vram_fraction=self.vram_fraction,
        )


@contextmanager
def native_backend():
    """TACEAseCalc sets process-wide acceleration flags during construction."""
    names = ["TACE_USE_" + k for k in ("OEQ", "CUE", "EQT", "COMPILE")]
    saved = {k: os.environ.get(k) for k in names}
    try:
        os.environ.update(dict.fromkeys(names, "0"))
        yield
    finally:
        for k, value in saved.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


class Session:
    """One serial run, possibly over many parents. Keep the two TACE backends distinct."""

    def __init__(self, config):
        self.config = config
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.set_num_threads(config.threads)
        name = config.device
        if name == "auto":
            name = "cuda" if torch.cuda.is_available() else "cpu"
        if (
            isinstance(name, str)
            and name.startswith("cuda:")
            and name[5:].isdigit()
            and int(name[5:]) >= torch.cuda.device_count()
        ):
            raise ValueError(
                f"GPU {name[5:]} unavailable ({torch.cuda.device_count()} visible). "
                "Check CUDA_VISIBLE_DEVICES and use a zero-based visible GPU index."
            )
        self.device = torch.device(name)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected device auto, cpu, cuda or cuda:N")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Check the GPU allocation with pusher doctor.")
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def resources(self, degree):
        return memory.snapshot(self.device, degree, loaded="calc" in self.__dict__)

    def budget(self, parent):
        resources = self.resources(memory.neighbors(parent))
        return self.config.budget(len(parent["geometry"]["species"]), resources=resources)

    @cached_property
    def weights(self):
        return ensure(self.config.tace, download=not self.config.offline)

    @cached_property
    def calc(self):
        if self.device.type != "cuda":
            raise RuntimeError(
                "Relaxation and phonon evaluation require CUDA. Run pusher doctor on a GPU node. "
                "Use pusher sample on a screened directory for CPU proposals."
            )
        with task("Loading TACE-OAM-L"), native_backend():
            return calculator(
                self.config.tace,
                self.device,
                vram_fraction=self.config.vram_fraction,
                download=not self.config.offline,
            )

    @cached_property
    def checkpoint_digest(self):
        if self.config.generator == "lowk":
            return None
        path = Path(self.config.checkpoint)
        digest = sha(path)
        for shipped, expected in ((JOINT, JOINT_SHA), (VARIABLE_JOINT, VARIABLE_JOINT_SHA)):
            if path.resolve() == shipped.resolve() and digest != expected:
                raise ValueError("Shipped joint checkpoint digest mismatch")
        return digest

    @cached_property
    def strategy(self):
        if self.config.strategy is not None:
            return self.config.strategy
        if self.checkpoint_digest in (JOINT_SHA, VARIABLE_JOINT_SHA):
            return "portfolio"
        state = torch.load(self.config.checkpoint, weights_only=True, map_location="cpu")
        return "portfolio" if state.get("format") == JOINT_FORMAT else "deterministic"

    @cached_property
    def model(self):
        if self.config.generator == "lowk":
            raise RuntimeError("LowK uses no displacement network")
        with native_backend(), flow_numerics(self.device):
            if self.checkpoint_digest == WEIGHTS_SHA256:
                flow = load_flow(self.config.checkpoint, sha(DEFAULT.parent / "settings.json"), self.device)
            else:
                flow = load_snapshot_flow(self.config.checkpoint, self.weights, self.device)
        if self.config.generator != "flow" and not isinstance(flow, JointFlow):
            raise ValueError("Source and fixed controls require a joint or folded checkpoint")
        return flow

    @cached_property
    def selector(self):
        cfg = self.config
        model, digest = load_selector(self.strategy, cfg.selector)
        if cfg.generator == "lowk" and digest != SELECTOR_SHA:
            raise ValueError("LowK requires the frozen v1.0 Portfolio selector")
        path = Path(cfg.selector or DEFAULT_SELECTOR).resolve()
        for shipped, expected in (
            (DEFAULT_SELECTOR, SELECTOR_SHA),
            (VARIABLE_SELECTOR, VARIABLE_SELECTOR_SHA),
        ):
            if digest and path == shipped.resolve() and digest != expected:
                raise ValueError("Shipped selector digest mismatch")
        return model, digest

    @cached_property
    def identity(self):
        from .variable import cell_identity

        cfg = self.config
        return dict(
            pusher=__version__,
            protocol=PROTOCOL,
            tace_sha256=TACE_SHA256,
            selector_sha256=self.selector[1],
            checkpoint_sha256=self.checkpoint_digest,
            strategy=self.strategy,
            temperature=cfg.temperature,
            diversity=cfg.diversity,
            samples=cfg.samples,
            max_sites=cfg.max_sites,
            parent_copies=cfg.parent_copies,
            max_force_sites=cfg.max_force_sites,
            vram_fraction=cfg.vram_fraction,
            generator=cfg.generator,
            runtime=self.runtime,
            **cell_identity(cfg.cell),
        )

    @cached_property
    def runtime(self):
        return dict(
            device=str(self.device),
            threads=self.config.threads,
            gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            packages={
                p: version(p)
                for p in (
                    "numpy",
                    "scipy",
                    "ase",
                    "phonopy",
                    "pymatgen-core",
                    "spglib",
                    "tace",
                    "e3nn",
                    "torch-geometric",
                    "matscipy",
                )
            },
        )
