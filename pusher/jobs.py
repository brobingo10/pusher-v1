"""Single and serial batch jobs. The physics pipeline owns all calculation state."""

import re
from functools import cache
from pathlib import Path

from .artifacts import bind, exclusive, load, save
from .progress import log, track
from .results import changed_exports, publish, summary, write_csv


def _stem(path):
    name = path.stem
    return re.sub(r"[^\w.-]+", "-", name).strip(".-") or "parent"


def output(path, name):
    if path is not None:
        return path
    # Allocate atomically so simultaneous jobs never select the same output.
    root = Path("results")
    root.mkdir(exist_ok=True)
    i = 1
    while True:
        path = root / (name if i == 1 else f"{name}-{i}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            i += 1


def _check_source(source):
    if source.is_dir():
        if not (source / "screen.json").is_file():
            raise ValueError(f"{source} is not a screened parent. Use pusher batch for an input directory.")
    elif not source.is_file():
        raise FileNotFoundError(f"Parent structure not found at {source}")
    else:
        from .structures import read_crystal

        try:
            read_crystal(source)
        except Exception as exc:
            raise ValueError(f"Cannot read {source} as one ordered, periodic CIF or POSCAR. {exc}") from exc


def _session(config):
    from .runtime import Session

    session = Session(config)
    label = str(session.device)
    if session.device.type == "cuda":
        label += f" · {session.runtime['gpu']}"
    name = "LowK" if config.generator == "lowk" else config.generator
    unit = "draw" if config.samples == 1 else "draws"
    log(f"{name} · {config.samples} {unit} · seed {config.seed} · {label}")
    return session


def _config(args):
    from .runtime import Config

    return Config(**{name: getattr(args, name) for name in Config.__dataclass_fields__})


def generate(args):
    from .pipeline import run_parent

    _check_source(args.parent)
    session = _session(_config(args))
    if args.parent.is_file() and session.device.type != "cuda":
        raise RuntimeError(
            "Screening a raw crystal requires CUDA. Run pusher doctor on a GPU node. "
            "For CPU sampling, supply a screened directory."
        )
    out = output(args.out, _stem(args.parent))
    log(f"Run directory · {out}")
    sampling = args.command == "sample"
    report = run_parent(args.parent, out, session, proposals_only=sampling)
    if sampling:
        return dict(
            run=str(out),
            state="awaiting evaluation",
            proposed=len(report["draws"]),
            reason=report["reason"],
            supercell_budget=report.get("supercell_budget"),
        )
    return publish(out, report, plots=not args.no_plots)


def resume(args):
    from . import pipeline

    if (args.run / "batch.json").is_file():
        return batch(args)
    report = pipeline.resume(
        args.run,
        device=args.device,
        threads=args.threads,
        tace=args.tace,
        offline=args.offline,
        checkpoint=args.checkpoint,
        selector=args.selector,
    )
    return publish(args.run, report, plots=not args.no_plots)


def _sources(paths):
    for path in paths:
        if path.is_dir() and not (path / "screen.json").is_file():
            for child in sorted(path.iterdir()):
                if child.is_file() and (
                    child.suffix.lower() in (".cif", ".vasp", ".poscar")
                    or child.name.upper() in ("POSCAR", "CONTCAR")
                ):
                    yield child
        else:
            yield path


_BUDGET_COLUMNS = ("parent_sites", "max_sites", "max_index", "largest_force_cell_sites")


def batch_summary(out):
    plan = load(out / "batch.json")
    records = out / "batch-results.json"
    saved = load(records) if records.is_file() else {}
    rows = []
    for i, path in enumerate(plan["parents"], 1):
        name = f"{i:03d}-{_stem(Path(path))}"
        row = dict(run=name, source=path, state="pending", proposed=None, strict=None, error=None)
        record = saved.get(name, {})
        row.update({key: record.get(key) for key in _BUDGET_COLUMNS})
        if record:
            row.update({key: record[key] for key in ("state", "proposed", "strict", "error")})
        rows.append(row)
    return dict(run=str(out), parents=rows)


def batch(args):
    from . import pipeline
    from .runtime import Config

    continuing = args.command == "resume"
    if continuing:
        out = args.run
        plan = load(out / "batch.json")
        options = dict(plan["config"])
        for name in ("device", "threads", "selector", "checkpoint"):
            if (value := getattr(args, name)) is not None:
                options[name] = value
        config = Config(**options, tace=args.tace, offline=args.offline)
    else:
        sources = list(dict.fromkeys(str(p.absolute()) for p in _sources(args.parents)))
        if not sources:
            raise ValueError("No CIF or POSCAR inputs found in the batch directory.")
        config = _config(args)
        options = {k: getattr(args, k) for k in Config.__dataclass_fields__ if k not in ("tace", "offline")}
        for k in ("selector", "checkpoint"):
            if options[k]:
                options[k] = str(options[k].absolute())
        plan = dict(parents=sources, config=options)
        out = output(args.out, "batch")
    log(f"Batch directory · {out}")
    with exclusive(out):
        path = out / "batch.json"
        if not path.exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Choose an empty output directory for the batch.")
        bind(path, plan)
        result = batch_summary(out)
        rows = result["parents"]

        @cache
        def session():
            return _session(config)

        for row in track(rows, "Processing parents"):
            target = out / row["run"]
            source = Path(row["source"])
            log(f"Parent · {row['run']}")
            try:
                resume_child = continuing and (target / "plan.json").is_file()
                complete = (
                    resume_child
                    and row["state"] == "complete"
                    and (target / "report.json").is_file()
                    and (not row["proposed"] or (target / "evaluation/summary.json").is_file())
                )
                if complete and (target / "manifest.json").is_file() and not changed_exports(target):
                    data = summary(target)
                else:
                    if resume_child:
                        report = pipeline._resume(target, lambda *_: session(), original=source)
                    else:
                        _check_source(source)
                        report = pipeline.run_parent(source, target, session())
                    data = publish(target, report, plots=not args.no_plots)
                budget = data.get("supercell_budget", {})
                row.update(
                    state="complete",
                    proposed=data["counts"]["proposed"],
                    strict=data["counts"]["strict"],
                    error=None,
                    **{key: budget.get(key) for key in _BUDGET_COLUMNS},
                )
            except Exception as exc:
                if args.debug:
                    raise
                row.update(state="failed", proposed=None, strict=None, error=str(exc) or type(exc).__name__)
                log(f"Failed · {row['error']}")
            save(out / "batch-results.json", {r["run"]: r for r in rows})
            write_csv(out / "summary.csv", rows)
        return result
