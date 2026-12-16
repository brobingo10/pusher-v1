"""Paired, per-parent physical validation with the original seed convention."""

from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

from pusher_model.inference import WEIGHTS_SHA256
from pusher_model.release_geometry import _Geometries
from pusher_model.saddle_experiment import _fingerprint
from pusher_selector.dataset import Release

from .artifacts import bind, exclusive, load, sha
from .pipeline import run_parent
from .runtime import Session


def parent_seed(seed, pid):
    return int(_fingerprint([seed, pid, "validation-generation"])[:15], 16)


def _cohort(release, cohort, ids):
    minimum = 2 if cohort == "multiple" else 1
    parents = {
        pid
        for pid, r in release.ledger.items()
        if r["state"] in ("multiple", "single") and r["distinct_verified"] >= minimum
    }
    if ids is not None:
        if not set(ids) <= parents:
            raise ValueError("Requested IDs must be in the selected validation cohort")
        parents = set(ids)
    if not parents:
        raise ValueError("Empty validation cohort")
    return sorted(parents)


def _archive_matches(release, rows, out, report):
    matcher = _Geometries()
    references = []
    for row in rows:
        release.verify_pair(row)
        references.append(matcher.add(row["daughter"], row["daughter_sha256"]))
    matched = []
    for daughter in report["daughters"]:
        if daughter["strict"]:
            key = matcher.add(load(out / daughter["record"])["geometry"], daughter["geometry_sha256"])
            if any(matcher.same(key, ref) for ref in references):
                matched.append(daughter["rep"])
    return matched


def validate(snapshot, out, config, cohort="multiple", ids=None, proposals_only=False):
    """Use only validation ledger entries and read labels after sampling."""
    release = Release(snapshot, "validation")
    if config.cell != "fixed" or release.identity["physics"].get("fixed_cell") is False:
        raise ValueError(
            "The v1.0 validation cohorts require a fixed-cell release. Use generate for variable cells."
        )
    train = Release(release.directory, "train")
    if train.ledger.keys() & release.ledger.keys() or {r["formula_key"] for r in train.ledger.values()} & {
        r["formula_key"] for r in release.ledger.values()
    }:
        raise ValueError("Parent or formula crosses the development split")
    session = Session(config)
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    selector = session.selector[0]
    if selector and (selector.get("trained_on") != "train" or selector["data"] != release.identity):
        raise ValueError("Selector and validation snapshot disagree")
    if session.checkpoint_digest != WEIGHTS_SHA256 and any(
        checkpoint["plan"]["data"].get(k) != v for k, v in release.identity.items()
    ):
        raise ValueError("Flow and validation snapshot disagree")
    parents = _cohort(release, cohort, ids)
    out = Path(out)
    with exclusive(out):
        bind(
            out / "study.json",
            dict(data=release.identity, cohort=cohort, parents=parents, seed=config.seed, **session.identity),
        )
        results = {}
        for pid in tqdm(parents, desc="Validation", unit="parent"):
            source = release.folder(pid)
            if sha(source / "screen.json") != release.ledger[pid]["screen_sha256"]:
                raise ValueError(f"Parent screen changed at {pid}")
            results[pid] = run_parent(
                source, out / pid, session, seed=parent_seed(config.seed, pid), proposals_only=proposals_only
            )
        if proposals_only:
            return {"parents": len(results), "proposed": sum(len(r["draws"]) for r in results.values())}
        pairs = release.grouped("pairs")
        rows = {}
        totals = Counter()
        for pid, report in results.items():
            hits = _archive_matches(release, pairs[pid], out / pid, report)
            counts = report["counts"]
            rows[pid] = dict(**counts, strict_archive_matches=hits)
            totals.update(counts)
            totals.update(
                parents=1,
                strict_parents=int(counts["strict"] > 0),
                multiple_strict=int(counts["strict"] > 1),
                strict_archive_matches=len(hits),
            )
        bind(out / "validation.json", dict(totals=totals, parents=rows))
        return dict(totals)
