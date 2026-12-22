"""Pusher command line. Keep help, version and diagnostics independent of Torch."""

import argparse
import importlib
import json
import logging
import os
import re
import sys
from pathlib import Path

from pusher_model.budget import LEGACY_SITES, VRAM_FRACTION, add_site_option

from . import __version__

try:
    from rich_argparse import RawDescriptionRichHelpFormatter as HelpFormatter
except ImportError:  # Allow --help and doctor to explain a broken installation.
    HelpFormatter = argparse.RawDescriptionHelpFormatter

RESEARCH = {
    "train": ("train_joint", "train a joint coefficient flow"),
    "train-selector": ("pusher_selector.train", "fit the parent selector"),
    "train-selector-vc": ("pusher_selector.vc_train", "fit the variable-cell selector"),
    "score": ("evaluate_joint", "score a joint checkpoint"),
}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"{self.prog}: error: {message}\nTry '{self.prog} --help'.\n")


def _device_name(value):
    if not re.fullmatch(r"cpu|auto|cuda(?::(?:0|[1-9][0-9]*))?", value):
        raise argparse.ArgumentTypeError("choose auto, cpu, cuda or cuda:N")
    return value


def _gpu(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError("supply a zero-based visible GPU index, e.g. --gpu 0")
    return f"cuda:{int(value)}"


def _device(parser, *, resume=False, doctor=False):
    group = parser.add_argument_group("compute and models")
    device = group.add_mutually_exclusive_group()
    device.add_argument(
        "--device",
        default=None if resume else "auto",
        type=_device_name,
        help="auto, cuda, cuda:N or cpu (screened sampling only)",
    )
    device.add_argument(
        "--gpu", dest="device", type=_gpu, metavar="N", help="use visible GPU N, starting at 0"
    )
    if not doctor:
        group.add_argument(
            "--threads", type=int, default=None if resume else 2, help="Torch CPU threads (default 2)"
        )
    group.add_argument("--tace", type=Path, help="local TACE-OAM-L.pt (overrides TACE_CHECKPOINT)")
    group.add_argument("--offline", action="store_true", help="never download model weights")


def _sampling(parser, *, validation=False, batch=False):
    from pusher_selector import STRATEGIES

    parser.add_argument(
        "--out", "-o", type=Path, required=validation, help="run directory (default under results/)"
    )
    parser.add_argument("--samples", type=int, default=4, help="attempts per parent (default 4)")
    add_site_option(parser, LEGACY_SITES if validation else "auto")
    parser.add_argument(
        "--parent-copies",
        type=int,
        help=f"cap auto at max({LEGACY_SITES}, K × parent sites) before memory checks",
        metavar="K",
    )
    parser.add_argument(
        "--max-force-sites",
        type=int,
        help="optional hard limit on force supercell sites including 4³ replication",
    )
    parser.add_argument(
        "--vram-fraction",
        type=float,
        default=VRAM_FRACTION,
        help=f"fraction of available GPU memory for force calculations (default {VRAM_FRACTION})",
    )
    parser.add_argument(
        "--seed", type=int, default=29 if validation else None, help="random seed (LowK default 29)"
    )
    if validation or batch:
        parser.set_defaults(parent_id=None)
    else:
        parser.add_argument("--parent-id", help="derive a study seed using this parent ID")
    _device(parser)
    advanced = parser.add_argument_group("proposal settings")
    if validation:
        parser.set_defaults(cell="fixed")
    else:
        advanced.add_argument(
            "--cell",
            choices=("fixed", "variable"),
            default="variable",
            help="relaxation policy (default variable, fixed requires a legacy generator)",
        )
    legacy = ("flow", "source", "fixed")
    advanced.add_argument(
        "--generator",
        choices=legacy if validation else ("lowk", *legacy),
        default="flow" if validation else "lowk",
        help="LowK by default for generation",
    )
    advanced.add_argument("--checkpoint", type=Path, help="legacy flow weights")
    advanced.add_argument("--selector", type=Path, help="custom selector file")
    advanced.add_argument(
        "--strategy", choices=STRATEGIES, metavar="NAME", help="selection strategy (LowK uses portfolio)"
    )
    advanced.add_argument("--temperature", type=float, default=1.0, help="sampling temperature (default 1)")
    advanced.add_argument("--diversity", type=float, default=1.0, help="portfolio diversity (default 1)")


def _display(parser, root=False):
    group = parser.add_argument_group("output")
    for flags, help_text in (
        (("--plain", "--non-interactive", "--no-color"), "plain HPC logs, no ANSI or live updates"),
        (("--no-progress",), "disable live bars"),
        (("--quiet", "-q"), "only show final results and errors"),
        (("--json",), "write the final result as JSON"),
        (("--debug",), "show tracebacks for troubleshooting"),
    ):
        group.add_argument(
            *flags, action="store_true", default=False if root else argparse.SUPPRESS, help=help_text
        )


def parser_for_cli(selected=None):
    parser = Parser(
        prog="pusher",
        formatter_class=HelpFormatter,
        description=f"Pusher {__version__}  ·  Generate and verify crystal daughters from unstable parents.",
        epilog="Examples\n  pusher generate parent.cif\n  pusher generate POSCAR --gpu 0\n  pusher doctor --download",
    )
    parser.add_argument("--version", action="version", version=__version__)
    _display(parser, root=True)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", title="commands")

    def add(name, help_text):
        return commands.add_parser(
            name, help=help_text, description=help_text.capitalize() + ".", formatter_class=HelpFormatter
        )

    for name, help_text in (
        ("generate", "screen, propose, relax and verify one crystal"),
        ("batch", "process multiple structures or directories on one device"),
        ("sample", "write unverified proposals only"),
    ):
        cmd = add(name, help_text)
        if name == "batch":
            cmd.add_argument("parents", type=Path, nargs="+", help="CIFs, POSCARs or folders of crystals")
        else:
            cmd.add_argument("parent", type=Path, help="ordered CIF, POSCAR or screened parent directory")
        _sampling(cmd, batch=name == "batch")
    for name, help_text in (
        ("resume", "continue interrupted work or finish a sample run"),
        ("summary", "inspect a run or batch without recalculation"),
        ("evaluate", "relax and verify an existing sample run"),
        ("verify", "independently replay signed forces on CPU"),
    ):
        cmd = add(name, help_text)
        cmd.add_argument("run", type=Path, help="Pusher output directory")
        if name in ("resume", "evaluate"):
            _device(cmd, resume=name == "resume")
        if name == "resume":
            cmd.add_argument(
                "--checkpoint", type=Path, help="original custom flow if sampling was interrupted"
            )
            cmd.add_argument(
                "--selector", type=Path, help="original custom selector if sampling was interrupted"
            )
        if name == "verify":
            cmd.add_argument(
                "--extra-q", action="store_true", help="add 64³ and off-grid checks of strict daughters"
            )
    doctor = add("doctor", "check dependencies, GPUs and model weights")
    _device(doctor, doctor=True)
    doctor.add_argument(
        "--download", "--fetch", action="store_true", help="warm the TACE cache and verify its digest"
    )
    validate = add("validate", "run the v1.0 fixed-cell validation study")
    validate.add_argument("--snapshot", type=Path, required=True)
    validate.add_argument("--cohort", choices=("multiple", "labeled"), default="multiple")
    validate.add_argument("--ids", nargs="+", help="restrict to these IDs within the cohort")
    validate.add_argument("--proposals-only", action="store_true")
    _sampling(validate, validation=True)
    for name, cmd in commands.choices.items():
        if name in ("generate", "batch", "evaluate", "resume"):
            cmd.add_argument("--no-plots", action="store_true", help="skip phonon PNGs")
        _display(cmd)
    for name, (module, description) in RESEARCH.items():
        cmd = add(name, description)
        if name == selected:
            mod = importlib.import_module(module)
            mod.configure(cmd)
            if name in ("train", "score"):
                from .weights import tace_path

                cmd.set_defaults(tace=tace_path())
            cmd.set_defaults(execute=mod.execute)
    return parser


def _run(args):
    from . import jobs, results
    from .progress import log

    if args.command == "summary":
        if (args.run / "batch.json").is_file():
            return jobs.batch_summary(args.run)
        return results.summary(args.run)
    if args.command == "batch":
        return jobs.batch(args)
    if args.command == "resume":
        return jobs.resume(args)
    if args.command == "verify":
        from .pipeline import verify

        if not (args.run / "report.json").is_file():
            raise ValueError(f"No completed report in {args.run}. Use pusher resume to finish the run.")
        verify(args.run, extra_q=args.extra_q)
        log("Independent replay passed")
        return results.summary(args.run)
    if args.command == "evaluate":
        from .pipeline import evaluate

        if not (args.run / "receipt.json").is_file():
            raise ValueError(
                f"No sampling receipt in {args.run}. Use pusher resume for interrupted sampling."
            )
        report = evaluate(
            args.run, device=args.device, threads=args.threads, tace=args.tace, offline=args.offline
        )
        return results.publish(args.run, report, plots=not args.no_plots)
    return jobs.generate(args)


def _execute(parser, args):
    if hasattr(args, "execute"):
        return args.execute(parser, args)
    if args.command == "validate":
        from .jobs import _config
        from .validation import validate

        result = validate(args.snapshot, args.out, _config(args), args.cohort, args.ids, args.proposals_only)
        print(json.dumps(result, indent=2))
        return
    if args.command == "doctor":
        from .doctor import diagnose

        if args.download and args.offline:
            parser.error("choose --download or --offline")
        try:
            from .ui import Display
        except ImportError:
            result = diagnose(args.device, args.tace, download=args.download, offline=args.offline)
            print(json.dumps(result, indent=2))
        else:
            with Display(args) as display:
                result = diagnose(args.device, args.tace, download=args.download, offline=args.offline)
            display.result(result)
        if not result["ok"]:
            raise SystemExit(1)
        return

    from .ui import Display

    display = Display(args)
    with display:
        if args.command != "summary":
            display.log(f"Pusher {__version__} · {args.command}")
        result = _run(args)
    display.result(result, timed=args.command != "summary")
    if any(p["state"] == "failed" for p in result.get("parents", [])) and args.command != "summary":
        raise SystemExit(1)


class _AccelerationNotice(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith("AOTI is not enabled for energy, forces, stress")


def main(argv=None):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    argv = list(sys.argv[1:] if argv is None else argv)
    selected = next((v for v in argv if not v.startswith("-")), None)
    notice = _AccelerationNotice()
    logging.getLogger().addFilter(notice)
    try:
        parser = parser_for_cli(selected)
        args = parser.parse_args(argv)
        _execute(parser, args)
    except KeyboardInterrupt:
        print("Interrupted. Use pusher resume RUN to continue saved work.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        if "--debug" in argv:
            raise
        message = str(exc) or type(exc).__name__
        if isinstance(exc, ImportError):
            message += ". Run pusher doctor and reinstall with python -m pip install ."
        elif isinstance(exc, (KeyError, json.JSONDecodeError)):
            message = f"Incomplete or invalid Pusher data ({message}). Check the input and run directory."
        elif "CUDA out of memory" in message:
            message = "GPU out of memory. Resume on a free GPU or start a new run with a smaller --max-sites."
        print(f"pusher: error: {message}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        logging.getLogger().removeFilter(notice)
