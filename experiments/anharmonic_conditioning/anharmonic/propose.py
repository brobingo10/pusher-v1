"""Freeze all validation starts before evaluation. Never look up a target here."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from pusher.artifacts import bind, load, save, sha
from pusher.pipeline import run_parent
from pusher.runtime import JOINT, Config, Session
from pusher.validation import parent_seed

from .data import TACE, cohort, release


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()


def assert_matched(draws, reference):
    if len(draws) != len(reference):
        raise ValueError("Draw counts differ")
    for draw, control in zip(draws, reference, strict=True):
        for key in (
            "selection",
            "seed",
            "probability",
            "parent",
            "source_cartesian_angstrom",
            "coefficient_basis",
            "signed_amplitudes_angstrom",
            "network_evaluations",
            "parent_encoder_evaluations",
        ):
            if draw[key] != control[key]:
                raise ValueError(f"Unmatched {key}")
        key = "joint_coefficients_angstrom"
        if draw[key]["source"] != control[key]["source"]:
            raise ValueError("Unmatched projected source")
        if "v1_proposal" in draw[key] or "v1_proposal" in control[key]:
            new, old = (draw, control) if "v1_proposal" in draw[key] else (control, draw)
            if new[key]["v1_proposal"] != old[key]["proposal"] or new[key]["decoded"] != old[key]["decoded"]:
                raise ValueError("The amplitude-only control changed the v1 solution")


def generate(args):
    r = release("validation")
    training = release("train")
    if r.ledger.keys() & training.ledger.keys() or {v["formula_key"] for v in r.ledger.values()} & {
        v["formula_key"] for v in training.ledger.values()
    }:
        raise ValueError("Family crosses splits")
    parents = cohort(r, args.cohort)
    config = Config(
        device=args.device,
        checkpoint=args.checkpoint or JOINT,
        tace=TACE,
        samples=args.samples,
        max_sites=48,
        strategy="portfolio",
    )
    if args.quartic:
        from .radial import RadialSession

        session = RadialSession(config, probe_batch_size=args.probe_batch_size)
    elif args.checkpoint is not None:
        from .sampling import ConditionedSession

        session = ConditionedSession(config, control=args.control, probe_batch_size=args.probe_batch_size)
    else:
        session = Session(config)
    selector = session.selector[0]
    if selector["trained_on"] != "train" or selector["data"] != r.identity:
        raise ValueError("Incompatible selector")
    checkpoint = torch.load(config.checkpoint, weights_only=True, map_location="cpu")
    plan = checkpoint["plan"]
    if plan.get("internal_holdout") is not None or any(
        plan["data"].get(k) != v for k, v in r.identity.items()
    ):
        raise ValueError("Expected a full training run on v1.0")
    t0 = timer(session.device)
    _ = session.model
    print(f"Loaded in {timer(session.device) - t0:.2f}s")
    for seed in args.seeds:
        path = args.out / f"s{seed}"
        bind(
            path / "study.json",
            dict(data=r.identity, cohort=args.cohort, parents=parents, seed=seed, **session.identity),
        )
        for pid in parents:
            folder = path / pid
            source = r.folder(pid)
            if sha(source / "screen.json") != r.ledger[pid]["screen_sha256"]:
                raise ValueError("Changed validation screen")
            done = (folder / "receipt.json").exists()
            start = timer(session.device)
            batch = run_parent(source, folder, session, seed=parent_seed(seed, pid), proposals_only=True)
            seconds = timer(session.device) - start
            if not done:
                save(folder / "proposal-time.json", dict(seconds=seconds))
            if args.match:
                compare = args.match / f"s{seed}" / pid
                reference = load(compare / "draws.json")
                assert_matched(batch["draws"], reference["draws"])
            print(seed, pid, f"{seconds:.3f}", [len(d["parent"]["species"]) for d in batch["draws"]])
            if args.probe_batch_size < 4 and session.device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[29])
    p.add_argument("--samples", type=int, choices=(1, 4), default=4)
    p.add_argument("--cohort", choices=["labeled", "multiple", "unsolved"], default="labeled")
    p.add_argument("--device", default="cuda:0")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument(
        "--quartic", action="store_true", help="Untrained amplitude-only readout of the v1 flow"
    )
    p.add_argument("--match", type=Path, help="Check exact source pairing with this baseline")
    p.add_argument("--control", default="measured", choices=("measured", "no-probes"))
    p.add_argument("--probe-batch-size", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    if args.control != "measured" and not args.checkpoint:
        p.error("Only a trained PES checkpoint supports --control no-probes")
    generate(args)
