"""Orchestrate one immutable parent run. Sampling and evaluation share exact coordinates."""

from pathlib import Path

from pusher_model.budget import VRAM_FRACTION
from pusher_model.daughter_physics import geometry_sha256
from pusher_selector.sample import screened_parent

from . import deduplication, memory, reduction
from .artifacts import bind, exclusive, load, serialize, sha
from .budget import check_force_size, check_memory, resolve
from .evaluation import measure
from .physics import DAUGHTER_VERIFICATION, POLICY, PROTOCOL, screen_parent
from .progress import log, task
from .replay import replay
from .runtime import SELECTOR_SHA, Config, Session
from .sampling import sample
from .structures import import_parent, read_crystal, write_cif
from .variable import cell_identity, nominal_work


def _prepare(source, out, session):
    folder = out / "parent"
    if source.is_dir():
        with task("Checking screened parent"):
            return import_parent(source, folder)
    with task("Screening parent at fixed lattice"):
        geometry = read_crystal(source)
        n = len(geometry["species"])
        check_force_size(n, session.config.max_force_sites)
        if session.device.type == "cuda":
            check_memory(
                n, session.resources(memory.neighbors(dict(geometry=geometry))), session.config.vram_fraction
            )
        screen = screen_parent(geometry, session.calc, folder)
        bind(folder / "replay.json", replay(folder, parent=True))
    write_cif(folder / "parent.cif", load(folder / "relaxed.json")["geometry"])
    if screen["decision"] != "qualified":
        return None, None, screen
    return screened_parent(folder)


def _receipt(out):
    return dict(
        plan_sha256=sha(out / "plan.json"),
        screen_sha256=sha(out / "parent/screen.json"),
        draws_sha256=sha(out / "draws.json"),
    )


def _budget(out, plan, parent, session=None):
    # Pin the resource decision before the first RNG draw. Verification is offline.
    resources = None
    if "vram_fraction" in plan and "max_force_sites" in plan:
        path = out / "resources.json"
        if session is not None and not path.exists():
            resources = session.resources(memory.neighbors(parent))
            bind(path, resources)
        else:
            resources = load(path)
    return resolve(
        len(parent["geometry"]["species"]),
        plan["max_sites"],
        plan.get("parent_copies"),
        plan.get("max_force_sites"),
        resources=resources,
        vram_fraction=plan.get("vram_fraction", VRAM_FRACTION),
    )


def _read_run(out):
    if load(out / "receipt.json") != _receipt(out):
        raise ValueError("Plan, screen or draws changed after sampling")
    plan = load(out / "plan.json")
    batch = load(out / "draws.json")
    if "input" in plan["source"]:
        _saved_source(out, plan)
    if plan["protocol"] != PROTOCOL:
        raise ValueError("Incompatible physics protocol")
    if plan.get("cell_protocol") != cell_identity(plan.get("cell", "fixed")).get("cell_protocol"):
        raise ValueError("Incompatible daughter cell protocol")
    if plan["generator"] == "lowk" and (
        plan.get("cell") != "variable"
        or plan["checkpoint_sha256"] is not None
        or plan["selector_sha256"] != SELECTOR_SHA
        or plan["strategy"] != "portfolio"
    ):
        raise ValueError("Incompatible LowK plan")
    if load(out / "parent/protocol.json") != POLICY:
        raise ValueError("Stored parent protocol changed")
    if batch["parent_decision"] == "qualified":
        parent, _, _ = screened_parent(out / "parent")
        if "max_force_sites" in plan:
            budget = _budget(out, plan, parent)
            if batch.get("supercell_budget") != budget:
                raise ValueError("Stored supercell budget disagrees with the parent or plan")
            cap = budget["max_sites"]
        else:
            cap = plan["max_sites"]
        if any(len(d["geometry"]["species"]) > cap for d in batch["draws"]):
            raise ValueError("Proposal exceeds the recorded site budget")
    if batch["draws"] and len(batch["draws"]) != plan["samples"]:
        raise ValueError("Missing proposals")
    return plan, batch


def _saved_source(out, plan):
    source = plan["source"]
    if "structure_sha256" not in source:
        return out / "parent"
    files = list((out / "input").glob("*"))
    if len(files) != 1:
        raise ValueError("Missing or ambiguous saved input. Repeat the original command with the same --out.")
    path = files[0]
    if path.name != source.get("input", path.name) or sha(path) != source["structure_sha256"]:
        raise ValueError("Saved parent differs from the original input")
    return path


def _propose(source, out, session, seed):
    identity = (
        {"screen_sha256": sha(source / "screen.json"), "protocol_sha256": sha(source / "protocol.json")}
        if source.is_dir()
        else {"structure_sha256": sha(source), "input": source.name}
    )
    plan = dict(session.identity, seed=seed, source=identity)
    if session.config.parent_id is not None:
        from .validation import parent_seed

        plan.update(study_seed=seed, parent_id=session.config.parent_id)
        seed = plan["seed"] = parent_seed(seed, session.config.parent_id)
    path = out / "plan.json"
    if not path.exists() and any(p.name != ".lock" for p in out.iterdir()):
        raise ValueError("Use an empty output directory or an existing Pusher run")
    if not source.is_dir() and session.device.type != "cuda":
        raise RuntimeError(
            "Screening a raw crystal requires CUDA. Use a screened directory for CPU sampling."
        )
    # An interrupted v1.3 run has a fixed integer cap and no policy fields.
    old = load(path) if path.exists() else plan
    legacy = "max_force_sites" not in old
    if legacy and old.get("pusher") == "1.3.0":
        # Never rewrite a pre-upgrade plan. All other settings must still match.
        plan["pusher"] = old["pusher"]
    if legacy and plan["max_force_sites"] is None and plan["parent_copies"] is None:
        del plan["max_force_sites"], plan["parent_copies"]
    if "vram_fraction" not in old and plan["vram_fraction"] == VRAM_FRACTION:
        del plan["vram_fraction"]
    bind(path, plan)
    if (out / "receipt.json").exists():
        return _read_run(out)[1]
    if source.is_file():
        # Preserve the original bytes, including the extension used by ASE.
        saved = out / "input" / source.name
        if not saved.exists():
            serialize(saved, lambda f: f.write(source.read_bytes()))
        if sha(saved) != identity["structure_sha256"]:
            raise ValueError("Parent file changed during preparation")
        source = saved
    parent, catalog, screen = _prepare(source, out, session)
    budget = None
    if parent is None:
        draws, reason = [], screen["reason"]
    else:
        budget = _budget(out, plan, parent, session)
        cap = budget["max_sites"]
        if "resources" in budget:
            log(
                f"Estimated peak · {budget['reserved_vram_bytes'] / 2**30:.2f} GiB reserved VRAM "
                f"· {budget['peak_ram_bytes'] / 2**30:.2f} GiB RAM · limited by {budget['limiting_factor']}"
            )
        log(
            f"Supercell budget · {budget['parent_sites']} parent sites · up to {cap} generation sites "
            f"· {budget['largest_force_cell_sites']} force sites"
        )
        draws, reason = sample(session, parent, catalog, seed, budget=budget)
    for i, draw in enumerate(draws):
        draw["cif"] = f"draw-{i + 1:03d}.cif"
        write_cif(out / "proposals" / draw["cif"], draw["geometry"])
    batch = dict(
        parent_decision=screen["decision"],
        condition_sha256=screen.get("condition_sha256"),
        spectrum_sha256=screen.get("spectrum_sha256"),
        reason=reason,
        draws=draws,
    )
    if budget and not legacy:
        batch["supercell_budget"] = budget
    bind(out / "draws.json", batch)
    bind(out / "receipt.json", _receipt(out))
    return batch


def _export(out, summary, *, checking):
    daughters = []
    for group in summary["groups"]:
        if group["decision"] != "qualified":
            continue
        i = group["rep"]
        item = reduction.verification_record(out / "evaluation" / str(i))
        g = item["geometry"]
        if geometry_sha256(g) != group["geometry_sha256"]:
            raise ValueError("Relaxed structure changed after evaluation")
        folder = "stable" if group["strict"] else "tolerance_only"
        stem = f"{folder}/daughter-{i + 1:03d}"
        if checking:
            if load(out / (stem + ".json")) != item:
                raise ValueError("Exported daughter record changed")
        else:
            bind(out / (stem + ".json"), item)
            write_cif(out / (stem + ".cif"), g)
        daughters.append(
            dict(
                rep=i,
                members=group["members"],
                strict=group["strict"],
                geometry_sha256=group["geometry_sha256"],
                cif=stem + ".cif",
                record=stem + ".json",
                fmax_ev_a=item["fmax_ev_a"],
                delta_mev_atom=summary["attempts"][i]["relaxed_mev_atom"],
                minima_thz=group["minima_thz"],
                **({"stress_gpa": item["stress_gpa"]} if summary.get("cell") == "variable" else {}),
            )
        )
    return daughters


def _evaluate(out, session):
    plan, batch = _read_run(out)
    cell = plan.get("cell", "fixed")
    folder = out / "evaluation"
    draws = batch["draws"]
    if draws:
        inputs = folder / "inputs.json"
        # Existing evaluations retain the policy under which their evidence was recorded.
        previous = load(inputs) if inputs.exists() else None
        if previous and previous["runtime"] != session.runtime:
            raise ValueError(
                f"Evaluation was started with {previous['runtime']['device']} and "
                f"{previous['runtime']['threads']} threads. Use pusher resume with the original environment."
            )
        # Do not pin a run to a runtime that cannot start the physical calculation.
        calc = None
        if not (folder / "summary.json").exists():
            sizes = {len(d["geometry"]["species"]) for d in draws}
            check_force_size(max(sizes), plan.get("max_force_sites"))
            if session.device.type == "cuda":
                saved = batch.get("supercell_budget", {}).get("resources")
                degree = (
                    saved["neighbors"] if saved else memory.neighbors(dict(geometry=draws[0]["geometry"]))
                )
                available = session.resources(degree)
                for size in sizes:
                    check_memory(size, available, plan.get("vram_fraction", VRAM_FRACTION))
            calc = session.calc
        reduce_cells = cell == "variable" and (previous is None or "reduction_protocol" in previous)
        physical = reduce_cells and (previous is None or "deduplication_protocol" in previous)
        adaptive = previous is None or "daughter_verification" in previous
        bind(
            inputs,
            dict(
                receipt_sha256=sha(out / "receipt.json"),
                protocol=PROTOCOL,
                runtime=session.runtime,
                **cell_identity(cell),
                **({"reduction_protocol": reduction.PROTOCOL} if reduce_cells else {}),
                **({"deduplication_protocol": deduplication.PROTOCOL} if physical else {}),
                **({"daughter_verification": DAUGHTER_VERIFICATION} if adaptive else {}),
            ),
        )
        summary = measure(
            folder,
            draws,
            calc,
            cell=cell,
            lowk=plan["generator"] == "lowk",
            reduce_cells=reduce_cells,
            physical_matching=physical,
            adaptive=adaptive,
        )
    else:
        summary = dict(protocol=PROTOCOL, attempts=[], groups=[], **cell_identity(cell))
    report = _report(out, plan, batch, summary, checking=False)
    bind(out / "report.json", report)
    return report


def _report(out, plan, batch, summary, *, checking):
    draws = batch["draws"]
    daughters = _export(out, summary, checking=checking)
    counts = dict(
        requested=plan["samples"],
        proposed=len(draws),
        representatives=len(summary["groups"]),
        qualified=len(daughters),
        strict=sum(d["strict"] for d in daughters),
        qualified_draws=sum(len(d["members"]) for d in daughters),
        strict_draws=sum(len(d["members"]) for d in daughters if d["strict"]),
        steps=sum(a["steps"] for a in summary["attempts"]),
    )
    if plan.get("cell") == "variable":
        counts.update(nominal_work(summary["attempts"], summary["groups"]))
    extra = {}
    if "supercell_budget" in batch:
        extra["supercell_budget"] = batch["supercell_budget"]
    if plan["generator"] == "lowk":
        extra["tolerance_only"] = [d for d in daughters if not d["strict"]]
        daughters = [d for d in daughters if d["strict"]]
        counts["tolerance_only"] = len(extra["tolerance_only"])
    return dict(
        parent_decision=batch["parent_decision"],
        reason=batch["reason"],
        counts=counts,
        receipt_sha256=sha(out / "receipt.json"),
        daughters=daughters,
        **extra,
        **summary,
    )


def run_parent(source, out, session, *, seed=None, proposals_only=False):
    """Reuse a serial Session across parents without sharing schedule history."""
    source, out = Path(source), Path(out)
    with exclusive(out):
        batch = _propose(source, out, session, session.config.seed if seed is None else seed)
        return batch if proposals_only else _evaluate(out, session)


def generate(parent, out, *, config=None, proposals_only=False):
    """Generate from a CIF, POSCAR or screened directory. Return the on-disk report."""
    return run_parent(parent, out, Session(config or Config()), proposals_only=proposals_only)


def evaluate(out, *, device="auto", threads=2, tace=None, offline=False):
    """Finish a proposals-only run, even when the proposals used another device."""
    out = Path(out)
    with exclusive(out):
        fraction = load(out / "plan.json").get("vram_fraction", VRAM_FRACTION)
        config = Config(device=device, threads=threads, tace=tace, offline=offline, vram_fraction=fraction)
        return _evaluate(out, Session(config))


def _completed(out):
    """Check the saved result against its inputs and summary without another eigensolve."""
    plan, batch = _read_run(out)
    if batch["draws"]:
        evidence = load(out / "evaluation/summary.json")
    else:
        evidence = dict(protocol=PROTOCOL, attempts=[], groups=[], **cell_identity(plan.get("cell", "fixed")))
    report = _report(out, plan, batch, evidence, checking=True)
    if report != load(out / "report.json"):
        raise ValueError("Report disagrees with saved evidence. Run pusher verify.")
    return report


def resume(
    out, *, device=None, threads=None, tace=None, offline=False, checkpoint=None, selector=None, session=None
):
    """Finish sampling, evaluation or export from the last verified stage."""
    out = Path(out)
    if not (out / "plan.json").is_file():
        raise ValueError(f"No run plan at {out}. Supply the directory printed by pusher generate or sample.")
    with exclusive(out):
        if (out / "report.json").is_file():
            log("Calculation complete · checking recorded results")
            return _completed(out)
        sampled = (out / "receipt.json").exists()
        plan = load(out / "plan.json")
        if session is None:
            # A CPU sample can start a fresh CUDA evaluation. Once a stage has
            # started, restore its recorded runtime and enforce the existing bindings.
            inputs = out / "evaluation/inputs.json"
            runtime = load(inputs)["runtime"] if inputs.exists() else ({} if sampled else plan["runtime"])
            options = dict(
                device=device or runtime.get("device", "auto"),
                threads=threads if threads is not None else runtime.get("threads", 2),
                tace=tace,
                offline=offline,
                vram_fraction=plan.get("vram_fraction", VRAM_FRACTION),
            )
            if not sampled:
                options.update(
                    {
                        k: plan[k]
                        for k in ("samples", "generator", "strategy", "temperature", "diversity", "max_sites")
                    }
                )
                options.update(
                    cell=plan.get("cell", "fixed"),
                    parent_copies=plan.get("parent_copies"),
                    max_force_sites=plan.get("max_force_sites"),
                    parent_id=plan.get("parent_id"),
                    seed=plan.get("study_seed", plan["seed"]),
                    checkpoint=checkpoint,
                    selector=selector,
                )
            session = Session(Config(**options))
        if not sampled:
            _propose(_saved_source(out, plan), out, session, session.config.seed)
        return _evaluate(out, session)


def verify(out, *, extra_q=False):
    """Recompute physical decisions from raw arrays without a flow or GPU."""
    out = Path(out)
    with exclusive(out):
        plan, batch = _read_run(out)
        cell = plan.get("cell", "fixed")
        report = load(out / "report.json")
        if report["receipt_sha256"] != sha(out / "receipt.json"):
            raise ValueError("Report belongs to another run")
        if "structure_sha256" in plan["source"]:
            replay(out / "parent", parent=True)
        if batch["draws"]:
            folder = out / "evaluation"
            inputs = load(folder / "inputs.json")
            if (
                inputs["receipt_sha256"] != report["receipt_sha256"]
                or inputs["protocol"] != PROTOCOL
                or inputs.get("cell", "fixed") != cell
                or inputs.get("cell_protocol") != plan.get("cell_protocol")
                or inputs.get("daughter_verification", DAUGHTER_VERIFICATION) != DAUGHTER_VERIFICATION
                or (
                    "reduction_protocol" in inputs
                    and (cell != "variable" or inputs["reduction_protocol"] != reduction.PROTOCOL)
                )
                or (
                    "deduplication_protocol" in inputs
                    and (
                        "reduction_protocol" not in inputs
                        or inputs["deduplication_protocol"] != deduplication.PROTOCOL
                    )
                )
            ):
                raise ValueError("Evaluation belongs to another run")
            summary = measure(
                folder,
                batch["draws"],
                None,
                checking=True,
                cell=cell,
                lowk=plan["generator"] == "lowk",
                reduce_cells="reduction_protocol" in inputs,
                physical_matching="deduplication_protocol" in inputs,
                adaptive="daughter_verification" in inputs,
            )
        else:
            summary = dict(protocol=PROTOCOL, attempts=[], groups=[], **cell_identity(cell))
        expected = _report(out, plan, batch, summary, checking=True)
        if expected != report:
            raise ValueError("Report disagrees with verified representatives")
        if extra_q:
            from .qscan import scan_verified

            extra = scan_verified(out, summary["groups"])
            bind(out / "extra-q.json", extra)
            return dict(report, extra_q=extra)
        return report
