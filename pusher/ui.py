"""Rich terminal output. Only the final result goes to stdout."""

import json
import os
import shlex
import sys
import time
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

from rich import box
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from .progress import reporting

STATUS = {
    "stable": "Stable",
    "unstable": "Unstable",
    "tolerance_only": "Tolerance only",
    "no_parent_instability": "No instability",
    "real_space_conflict": "Cell conflict",
    "fc3_veto": "3³ veto",
    "nonconverged": "Unconverged",
    "parent_equivalent": "Parent return",
    "not_lower": "No energy gain",
}
REASONS = {
    "no_parent_instability": "The parent has no instability below −0.10 THz on the screening grids.",
    "gamma_translations": "The three translations at Γ could not be isolated.",
    "force_above_tolerance": "The parent residual forces exceed 0.001 eV/Å.",
    "relaxation": "Parent relaxation did not converge.",
    "real_space_conflict": "The two force cells disagree about parent instability.",
}


def _console(stream, plain):
    interactive = stream.isatty() and not plain and os.getenv("TERM") != "dumb"
    return Console(
        file=stream,
        force_terminal=interactive,
        color_system="auto" if interactive else None,
        highlight=False,
        markup=False,
        width=None if interactive else 112,
    )


def count(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


class _Counts(MofNCompleteColumn):
    def render(self, task):
        return Text() if task.total is None else super().render(task)


def _table(*columns):
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", pad_edge=False, show_edge=False)
    for name in columns:
        table.add_column(
            name,
            justify="right"
            if name in ("Atoms", "ΔE (meV/atom)", "Min ν (THz)", "Strict", "Proposed")
            else "left",
        )
    return table


def _number(x):
    if x is None:
        return "—"
    if 0 < abs(x) < 0.0001:
        return f"{x:+.2e}"
    return f"{x:+.4f}"


class Display(ExitStack):
    def __init__(self, args):
        super().__init__()
        self.start = time.monotonic()
        self.json = args.json
        self.silent = args.quiet or args.json
        plain = args.plain or "NO_COLOR" in os.environ
        self.out = _console(sys.stdout, plain)
        self.err = _console(sys.stderr, plain)
        self.progress = None
        if self.err.is_terminal and not (self.silent or args.no_progress):
            self.progress = Progress(
                SpinnerColumn(style="cyan"),
                TextColumn("{task.description}", markup=False),
                BarColumn(bar_width=None, complete_style="cyan", finished_style="green"),
                _Counts(),
                TimeElapsedColumn(),
                console=self.err,
                transient=True,
                refresh_per_second=8,
                redirect_stdout=False,
                redirect_stderr=False,
            )

    def __enter__(self):
        if self.progress:
            self.enter_context(self.progress)
        self.enter_context(reporting(self))
        return self

    def elapsed(self):
        return str(timedelta(seconds=int(time.monotonic() - self.start)))

    def log(self, message):
        if not self.silent:
            self.err.print(Text.assemble((self.elapsed(), "dim"), "  ", str(message)), soft_wrap=True)

    def result(self, result, *, timed=True):
        if self.json:
            if timed and "checks" not in result:
                result = dict(result, elapsed_seconds=round(time.monotonic() - self.start, 3))
            print(json.dumps(result, allow_nan=False))
            return
        if "checks" in result:
            table = _table("Check", "Status", "Details")
            for c in result["checks"]:
                color = {"error": "bold red", "ok": "green", "info": "cyan"}[c["status"]]
                table.add_row(c["name"], Text(c["status"].upper(), style=color), c["detail"])
            self.out.print(table)
            self.out.print("Checks passed." if result["ok"] else "Resolve the errors above before running.")
            return
        if budget := result.get("supercell_budget"):
            limit = budget.get("limiting_factor", "request")
            self.out.print(
                f"Site cap {budget['max_sites']} ({limit})  ·  {budget['max_index']} parent copies max"
                f"  ·  up to {budget['largest_force_cell_sites']:,} force sites",
                style="dim",
            )
        if "parents" in result:
            table = _table("Run", "Input", "State", "Proposed", "Strict")
            for p in result["parents"]:
                numbers = [str(p[k]) if p[k] is not None else "—" for k in ("proposed", "strict")]
                table.add_row(p["run"], p["source"], p["state"], *numbers)
            self.out.print(table)
            for p in result["parents"]:
                if p.get("error"):
                    self.out.print(f"{p['run']} · {p['error']}", style="red")
        elif result["state"] == "complete":
            self._structures(result)
        else:
            state = result["state"]
            if "proposed" in result:
                self.out.print(f"{count(result['proposed'], 'unverified proposal')} · {state}")
                if result.get("reason"):
                    self.out.print(REASONS.get(result["reason"], result["reason"]))
            else:
                self.out.print(state.capitalize())
            self.out.print(f"Continue with pusher resume {shlex.quote(result['run'])}")
        suffix = f"  ·  elapsed {self.elapsed()}" if timed else ""
        self.out.print(f"Run directory  {result['run']}{suffix}", style="bold", soft_wrap=True)

    def _structures(self, result):
        counts = result["counts"]
        self.out.print(
            f"{count(counts['strict'], 'strict daughter')}  ·  {counts['qualified']} qualified  ·  "
            f"{count(counts['proposed'], 'proposal')}",
            style="bold",
        )
        table = _table("Structure", "Space group", "Atoms", "ΔE (meV/atom)", "Min ν (THz)", "Stability")
        for r in result["rows"]:
            status = r["stability"]
            label = STATUS.get(status, status.replace("_", " ").capitalize())
            if status == "duplicate":
                label = f"Duplicate {r['reason'].removeprefix('draw-')}"
            color = {"stable": "bold green", "unstable": "red", "tolerance_only": "yellow"}.get(status, "")
            sg = f"{r['space_group']} ({r['space_group_number']})" if r["space_group"] else "—"
            table.add_row(
                r["structure"],
                sg,
                str(r["atoms"]),
                _number(r["delta_mev_atom"]),
                _number(r["min_frequency_thz"]),
                Text(label, style=color),
            )
        self.out.print(table)
        if reason := result.get("reason"):
            self.out.print(REASONS.get(reason, reason))
        if counts["proposed"]:
            self.out.print(
                "Stable means qualified with nonnegative minima on all four primary grids.", style="dim"
            )
            skipped = sum(r["stability"] == "fc3_veto" for r in result["rows"])
            if skipped:
                self.out.print(
                    f"3³ veto · skipped 4³ for {count(skipped, 'representative')}.",
                    style="dim",
                )
            if (Path(result["run"]) / "summary.csv").is_file():
                prefix = "Strict structures in stable/ · " if counts["strict"] else ""
                self.out.print(prefix + "All attempts in summary.csv")
        if extra := result.get("extra_q"):
            self.out.print(
                f"Extra probes · {extra['nonnegative']} of {len(extra['groups'])} remain nonnegative."
            )
