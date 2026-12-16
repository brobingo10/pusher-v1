"""Pusher command-line interface."""

import argparse
import json
import os
from pathlib import Path

from . import __version__


def _device(parser):
    from .runtime import tace_path

    parser.add_argument(
        "--device", default="auto", help="auto, cuda:N or cpu (proposals on screened parents)"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--tace", type=Path, default=tace_path(), help="pinned TACE-OAM-L.pt or TACE_CHECKPOINT"
    )


def _sampling(parser, *, validation=False):
    from pusher_selector.schedule import STRATEGIES

    parser.add_argument("--out", type=Path, required=True, help="new or matching output directory")
    parser.add_argument("--samples", type=int, default=4, help="attempts per parent (default 4)")
    parser.add_argument(
        "--max-sites", type=int, default=48, help="bound on each generation cell (default 48)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=29 if validation else None,
        help="sampling seed (default 29 for LowK and validation, 13 for legacy generation)",
    )
    if not validation:
        parser.add_argument(
            "--parent-id", help="derive the per-parent study seed from --seed and this root ID"
        )
    parser.add_argument("--checkpoint", type=Path, help="override the flow for this cell policy")
    parser.add_argument("--selector", type=Path, help="override fitted weights")
    parser.add_argument(
        "--strategy", choices=STRATEGIES, help="portfolio for joint and folded, deterministic for older flows"
    )
    legacy = ("flow", "source", "fixed")
    parser.add_argument(
        "--generator",
        choices=legacy if validation else ("lowk", *legacy),
        default="flow" if validation else "lowk",
        help="LowK by default for generation. Choose flow for legacy checkpoints.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--diversity", type=float, default=1.0)
    _device(parser)


def parser_for_cli():
    import evaluate_joint
    import train_joint
    from pusher_selector import train as train_selector
    from pusher_selector import vc_train

    parser = argparse.ArgumentParser(
        prog="pusher", description="Generate and verify crystal daughters with LowK."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("generate", "propose, relax, deduplicate and verify daughters"),
        ("sample", "write raw, unverified proposals only"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "parent", type=Path, help="ordered CIF, POSCAR or TACE-screened parent directory"
        )
        command.add_argument(
            "--cell",
            choices=("fixed", "variable"),
            default="variable",
            help="daughter cell policy (default variable). Use --generator flow --cell fixed for v1.0.",
        )
        _sampling(command)
    finish = commands.add_parser("evaluate", help="relax and verify an existing sample run")
    finish.add_argument("run", type=Path)
    _device(finish)
    verify = commands.add_parser("verify", help="replay a completed run from signed forces on CPU")
    verify.add_argument("run", type=Path)
    verify.add_argument(
        "--extra-q",
        action="store_true",
        help="also scan strict daughters on a 64³ mesh and at off-grid wavevectors, saving extra-q.json",
    )
    validate = commands.add_parser("validate", help="run the v1.0 fixed-cell validation study")
    validate.add_argument("--snapshot", type=Path, required=True)
    validate.add_argument("--cohort", choices=("multiple", "labeled"), default="multiple")
    validate.add_argument("--ids", nargs="+", help="restrict to these IDs within the cohort")
    validate.add_argument("--proposals-only", action="store_true")
    _sampling(validate, validation=True)
    validate.set_defaults(cell="fixed", parent_id=None)
    for name, module in (
        ("train", train_joint),
        ("train-selector", train_selector),
        ("train-selector-vc", vc_train),
        ("score", evaluate_joint),
    ):
        command = commands.add_parser(name, help=module.__doc__, description=module.__doc__)
        module.configure(command)
        command.set_defaults(execute=module.execute)
    return parser


def main(argv=None):
    # Match the workers' BLAS behavior, including before the first TACE import.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    from .pipeline import Config, evaluate, generate, verify

    try:
        if hasattr(args, "execute"):
            return args.execute(parser, args)
        if args.command == "verify":
            report = verify(args.run, extra_q=args.extra_q)
        elif args.command == "evaluate":
            report = evaluate(args.run, device=args.device, threads=args.threads, tace=args.tace)
        else:
            cfg = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
            if args.command == "validate":
                from .validation import validate

                result = validate(args.snapshot, args.out, cfg, args.cohort, args.ids, args.proposals_only)
                print(json.dumps(result, indent=2))
                return
            report = generate(args.parent, args.out, config=cfg, proposals_only=args.command == "sample")
        if "draws" in report:
            print(f"Saved {len(report['draws'])} unverified proposals in {args.out}")
        else:
            counts = report["counts"]
            print(
                f"{counts['strict']} distinct strict daughters, {counts['qualified']} qualifying "
                f"from {counts['proposed']} proposals. See {getattr(args, 'out', None) or args.run}/report.json"
            )
        if report.get("reason"):
            print(report["reason"])
        if "extra_q" in report:
            extra = report["extra_q"]
            print(
                f"{extra['nonnegative']} of {len(extra['groups'])} strict daughters remain nonnegative "
                f"on the additional probes. See {args.run}/extra-q.json"
            )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
