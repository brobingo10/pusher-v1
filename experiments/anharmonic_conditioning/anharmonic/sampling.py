"""Add probes to the JointContext once, before any solver evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import torch
from pusher.artifacts import load, sha
from pusher.pipeline import run_parent
from pusher.runtime import SELECTOR_SHA, Config, Session, native_backend
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics
from pusher_model.joint_flow import (
    JOINT_SETTINGS,
    JointContext,
    JointFlow,
    decode_target,
    matvec,
    pad_records,
    proposal_coefficients,
)
from pusher_model.phonon_diffusion import AdapterConfig
from pusher_model.saddle_modes import MODE_FEATURES
from pusher_model.tace_encoder import TACE_SHA256, TACEEncoder
from torch import nn

from .data import MANIFEST, ROOT, TACE
from .estimator import ESTIMATOR_SETTINGS, Estimator
from .probes import SETTINGS, measure
from .velocity import FORMAT, MIXED, VARIANTS, PESVelocity


@dataclass
class PESContext(JointContext):
    probe_work: list[dict]


def solve_coefficients(velocity, context, start, solver, *, work=None, coefficients=None):
    """Adapter for an alternate solver, retaining the v1 physical readout.

    solver(velocity, batch, scaled_source, *, work) must return the final
    transformed state and charge its own network evaluations. The probe
    tensors are already in batch and do not depend on the numerical method.
    """
    batch = context.joint
    padded = nn.utils.rnn.pad_sequence(
        [v.flatten() for v in start.split(context.site_counts)], batch_first=True
    )
    source = matvec(batch["dual"], padded)
    state = solver(velocity, batch, source / FLOW_SETTINGS["source_mode_rms_angstrom"], work=work)
    if (
        not isinstance(state, torch.Tensor)
        or state.shape != source.shape
        or state.device != source.device
        or state.dtype != source.dtype
        or not torch.isfinite(state).all()
    ):
        raise ValueError("Invalid solver output")
    if torch.any(state.masked_select(batch["groups"].sum(1) == 0) != 0):
        raise ValueError("Solver populated padded coefficients")
    final = proposal_coefficients(batch, state)
    if not torch.isfinite(final).all():
        raise ValueError("Invalid decoded proposal")
    if coefficients is not None:
        coefficients.update(source=source, decoded=decode_target(state), proposal=final)
    # Preserve the production transverse amplitude even for a one-step solver.
    steps = FLOW_SETTINGS["steps"]
    decay = (1 - JOINT_SETTINGS["orthogonal_decay"] / steps) ** steps
    field = matvec(batch["basis"], final) + decay * (padded - matvec(batch["basis"], source))
    return context.centered(
        torch.cat([v[: 3 * n].reshape(n, 3) for v, n in zip(field, context.site_counts, strict=True)])
    )


class ConditionedJointFlow(JointFlow):
    """The v1 encoder, source law, Portfolio interface, caps and default transport."""

    def __init__(
        self,
        embedding,
        config,
        variant,
        *,
        control="measured",
        probe_batch_size=SETTINGS["batch_size"],
        estimator=None,
    ):
        super().__init__(embedding, config)
        if control not in ("measured", "no-probes"):
            raise ValueError("Unknown conditioning control")
        if estimator is not None and variant != "scalar":
            raise ValueError("The scan estimator requires the scalar branch")
        if type(probe_batch_size) is not int or not 1 <= probe_batch_size <= SETTINGS["batch_size"]:
            raise ValueError("Invalid force batch size")
        self.estimator = estimator
        self.control = "estimated" if estimator is not None and control == "measured" else control
        self.probe_batch_size = probe_batch_size
        self.velocity = PESVelocity(embedding.output_dim, config.width, variant=variant)
        if self.measured:
            self.backbone.model.reset_target_property(["energy"])

    @property
    def measured(self):
        return self.velocity.variant != "masked" and self.control == "measured"

    def encode_descriptors(self, batch, cells, descriptors):
        context = super().encode_descriptors(batch, cells, descriptors)
        records, costs = [], []
        for i, cell in enumerate(cells):
            coord = {k: context.joint[k][i] for k in ("groups", "basis", "dual")}
            mixed = self.velocity.variant in MIXED
            if self.measured:
                response, cost = measure(
                    self.backbone, cell, coord, mixed=mixed, batch_size=self.probe_batch_size
                )
            else:
                m = 1 if mixed else len(cell.mass_bases)
                k = sum(b.shape[-1] for b in cell.mass_bases)
                response = dict(
                    pes_mask=torch.zeros(m),
                    pes_features=torch.zeros(m, len(SETTINGS["features"])),
                    **{key: torch.zeros(m, k) for key in ("pes_axis", "pes_even", "pes_odd")},
                )
                cost = dict(
                    force_probe_evaluations=0, force_probe_atoms=0, radii_angstrom=[], stiffness_ev_a2=[]
                )
            records.append(response)
            costs.append(cost)
        context.joint.update({k: v.to(descriptors) for k, v in pad_records(records).items()})
        if self.control == "estimated":
            data = context.joint
            data["pes_features"] = self.estimator(data["features"])
            data["pes_mask"] = (data["groups"].sum(-1) > 0).to(descriptors)
        return PESContext(**vars(context), probe_work=costs)

    def integrate(self, context, start, *, work=None, coefficients=None, solver=None):
        # Portfolio passes parent_encoder_evaluations=0 on a reused context.
        if work is not None:
            fresh = bool(work.get("parent_encoder_evaluations", 1))
            for key in ("force_probe_evaluations", "force_probe_atoms"):
                calls = sum(r[key] for r in context.probe_work) if fresh else 0
                work[key] = work.get(key, 0) + calls
            work["probe_cache_hit"] = not fresh and self.measured
            work["probe_radii_angstrom"] = [r["radii_angstrom"] for r in context.probe_work]
            work["probe_stiffness_ev_a2"] = [r["stiffness_ev_a2"] for r in context.probe_work]
        if solver is None:
            return super().integrate(context, start, work=work, coefficients=coefficients)
        return solve_coefficients(self.velocity, context, start, solver, work=work, coefficients=coefficients)


def read_checkpoint(path, *, full=True):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(
        format=FORMAT,
        tace_sha256=TACE_SHA256,
        probe_settings=SETTINGS,
        joint_settings=JOINT_SETTINGS,
        mode_features=list(MODE_FEATURES),
        flow_settings=FLOW_SETTINGS,
        adapter_config=asdict(AdapterConfig()),
    )
    if any(ckpt.get(k) != value for k, value in expected.items()):
        raise ValueError("Incompatible anharmonic checkpoint schema, force model or settings")
    plan = ckpt["plan"]
    if (
        plan["variant"] not in VARIANTS
        or (full and plan["internal_holdout"] is not None)
        or plan["data"]["manifest_sha256"] != MANIFEST
    ):
        raise ValueError("Expected a compatible full training run")
    if ckpt["epoch"] != plan["epochs"] or ckpt["modules"]["adapter"]:
        raise ValueError("Incomplete or incompatible training run")
    states = [ckpt["modules"]["velocity"]]
    if "estimator" in ckpt:
        estimator = ckpt["estimator"]
        if (
            estimator["settings"] != ESTIMATOR_SETTINGS
            or plan["variant"] != "scalar"
            or estimator["training"]["split"] != "train"
            or estimator["training"]["data"] != plan["data"]
        ):
            raise ValueError("Incompatible fitted scan estimator")
        states.append(estimator["state"])
    if not all(torch.isfinite(tensor).all() for state in states for tensor in state.values()):
        raise ValueError("Nonfinite parameters in checkpoint")
    return ckpt


def published_checkpoint(version="v1.1", *, directory=ROOT / "models"):
    """Return the published candidate only after checking its identity and training plan."""
    if version != "v1.1":
        raise ValueError("Unknown anharmonic model version")
    spec = load(directory / f"{version}.json")
    path = directory / "joint-pes.pt"
    if spec["checkpoint"] != path.name or spec["sha256"] != sha(path):
        raise ValueError("The published model checkpoint has changed")
    state = read_checkpoint(path)
    plan = state["plan"]
    checks = dict(
        version=version,
        format=FORMAT,
        selector_sha256=SELECTOR_SHA,
        tace_sha256=TACE_SHA256,
        manifest_sha256=MANIFEST,
        variant=plan["variant"],
        snapshot=plan["data"]["snapshot"],
        training_seed=plan["seed"],
        training_views=plan["train_views"],
        epochs=state["epoch"],
        parameters=plan["trainable_parameters"],
        solver=FLOW_SETTINGS["solver"],
        steps=FLOW_SETTINGS["steps"],
        probe_settings=SETTINGS["version"],
        probe_forces_per_uncached_eigenspace=2,
    )
    if plan["variant"] != "scaled_vector" or any(spec.get(k) != v for k, v in checks.items()):
        raise ValueError("Incompatible published model specification")
    return path


@torch.inference_mode(False)
def load_conditioned(
    path, tace=TACE, device="cpu", *, control="measured", probe_batch_size=SETTINGS["batch_size"]
):
    ckpt = read_checkpoint(path)
    device = torch.device(device)
    with native_backend(), flow_numerics(device):
        estimator = None
        if "estimator" in ckpt:
            estimator = Estimator()
            estimator.load_state_dict(ckpt["estimator"]["state"], strict=True)
        model = ConditionedJointFlow(
            TACEEncoder(tace),
            AdapterConfig(**ckpt["adapter_config"]),
            ckpt["plan"]["variant"],
            control=control,
            probe_batch_size=probe_batch_size,
            estimator=estimator,
        )
        model.velocity.load_state_dict(ckpt["modules"]["velocity"], strict=True)
        return model.to(device).eval()


class ConditionedSession(Session):
    """Opt in via a local session. Existing v1.0 config and loader remain intact."""

    def __init__(self, config, *, control="measured", probe_batch_size=SETTINGS["batch_size"]):
        if config.generator != "flow" or config.strategy not in (None, "portfolio"):
            raise ValueError("This extension uses the unmodified Portfolio flow schedule")
        super().__init__(config)
        self.control = control
        self.probe_batch_size = probe_batch_size

    @cached_property
    def strategy(self):
        return "portfolio"

    @cached_property
    def model(self):
        return load_conditioned(
            self.config.checkpoint,
            self.config.tace,
            self.device,
            control=self.control,
            probe_batch_size=self.probe_batch_size,
        )

    @cached_property
    def identity(self):
        options = dict(
            format=FORMAT, variant=self.model.velocity.variant, control=self.model.control, settings=SETTINGS
        )
        if self.model.estimator is not None:
            options["estimator"] = ESTIMATOR_SETTINGS
        if self.probe_batch_size != SETTINGS["batch_size"]:
            options.update(runtime_batch_size=self.probe_batch_size)
        return dict(super().identity, conditioning=options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True, help="Already screened v1 parent directory")
    model = p.add_mutually_exclusive_group()
    model.add_argument(
        "--model", choices=("v1.1",), default="v1.1", help="Published candidate (default v1.1)"
    )
    model.add_argument("--checkpoint", type=Path, help="Explicit path for other training runs and controls")
    p.add_argument("--tace", type=Path, default=TACE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--control", choices=["measured", "no-probes"], default="measured")
    p.add_argument("--probe-batch-size", choices=range(1, 5), type=int, default=SETTINGS["batch_size"])
    args = p.parse_args()
    if not args.parent.is_dir():
        p.error("Use a screened parent. This command performs no phonon calculation.")
    config = Config(
        samples=args.samples,
        seed=args.seed,
        device=args.device,
        strategy="portfolio",
        checkpoint=args.checkpoint or published_checkpoint(args.model),
        tace=args.tace,
    )
    session = ConditionedSession(config, control=args.control, probe_batch_size=args.probe_batch_size)
    batch = run_parent(args.parent, args.out, session, proposals_only=True)
    print(f"{len(batch['draws'])} unrelaxed draws in {args.out}")
