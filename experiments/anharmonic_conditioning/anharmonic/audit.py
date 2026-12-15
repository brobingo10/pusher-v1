"""Audit the fixed training matrix, shipped baseline and sealed study inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import load, save, sha
from pusher.pipeline import _read_run
from pusher.runtime import JOINT, JOINT_SHA, SELECTOR_SHA
from pusher.validation import parent_seed
from pusher_model.tace_encoder import TACE_SHA256
from train_joint import fold

from .analysis import check_study, write_csv
from .bank import BANK, attach_probes
from .cache import check_base, load_cache
from .cost import probe_cost
from .data import TACE, V1, cohort, release
from .decompose import soft, soft_rms
from .propose import assert_matched
from .sampling import read_checkpoint
from .velocity import VARIANTS, probe_batch

OUT = Path("reports")
RES = Path("results")
SCRIPTS = (
    "pusher_model/anharmonic.py",
    "pusher_model/joint_flow.py",
    "pusher_selector/schedule.py",
    "pusher/physics.py",
    "pusher/evaluation.py",
    "train_joint.py",
)
WEIGHTS = {
    "pes": "joint-pes.pt",
    "mixed": "joint-pes-mixed.pt",
    "estimated": "joint-pes-estimated.pt",
    "masked": "joint-pes-masked.pt",
    "scalar": "joint-pes-scalar.pt",
    "scaled": "joint-pes-scaled.pt",
    "invariant": "joint-pes-invariant.pt",
    "vector": "joint-pes-vector.pt",
    "unscaled_mix": "joint-pes-unscaled-mix.pt",
}


def training(model_hashes):
    state = load_cache(RES / "train.pt")
    cache_sha = sha(RES / "train.pt")
    old = V1 / "results/joint-cache.pt"
    if old.is_file():
        check_base(dict(state, tensors=probe_batch(state["tensors"], "masked")), old)
        original = torch.load(old, map_location="cpu", weights_only=True)
    else:
        original = dict(state, tensors=probe_batch(state["tensors"], "masked"))
    for variant in ("masked", "scaled_vector", "scaled_mix"):
        expected = probe_batch(state["tensors"], variant)
        joined = attach_probes(original, variant)
        if joined.keys() != expected.keys() or not all(
            torch.equal(x, expected[k]) for k, x in joined.items()
        ):
            raise ValueError("Supplement does not reproduce the training tensors")
    runs = []
    for seed in (13, 17, 29):
        for k in (None, 0, 1, 2, 3, 4):
            split = "full" if k is None else f"fold{k}"
            held = [i for i, r in enumerate(state["labels"]) if fold(r["formula"]) == k]
            for v in VARIANTS:
                d = RES / f"training/s{seed}" / split / v
                rec = load(d / "done.json")
                plan = load(d / "plan.json")
                history = load(d / "history.json")
                ckpt = read_checkpoint(d / "final.pt", full=False)
                if (
                    sha(d / "final.pt") != rec["sha256"]
                    or plan != ckpt["plan"]
                    or plan["cache_sha256"] != cache_sha
                    or plan["variant"] != v
                    or plan["seed"] != seed
                    or plan["data"] != state["data"]
                    or plan["internal_holdout"] != k
                    or plan["train_views"] != len(state["labels"]) - len(held)
                    or len(history) != 50
                    or history[-1]["epoch"] != 50
                ):
                    raise ValueError(f"Inconsistent training record at {d}")
                if k is not None and [r["view"] for r in load(d / "dev.json")] != held:
                    raise ValueError("Unexpected development predictions")
                runs.append(
                    dict(
                        seed=seed,
                        split=split,
                        variant=v,
                        train_views=plan["train_views"],
                        dev_views=len(held),
                        parameters=plan["trainable_parameters"],
                        final_mse=history[-1]["train_mse"],
                        seconds=rec["seconds"],
                        sha256=rec["sha256"],
                    )
                )
    write_csv(OUT / "training.csv", runs)
    shipped = torch.load(JOINT, weights_only=True, map_location="cpu")["modules"]["velocity"]
    fitted = read_checkpoint(Path("models") / WEIGHTS["masked"])["modules"]["velocity"]
    if not all(torch.equal(t, fitted[k]) for k, t in shipped.items()):
        raise ValueError("Masked refit differs from production")
    for arm, variant in (
        ("pes", "scaled_vector"),
        ("mixed", "scaled_mix"),
        ("scalar", "scalar"),
        ("masked", "masked"),
        ("invariant", "invariant"),
        ("vector", "vector"),
        ("scaled", "scaled"),
        ("unscaled_mix", "mixed"),
    ):
        if model_hashes[arm] != sha(RES / "training/s13/full" / variant / "final.pt"):
            raise ValueError("Exported model differs from full seed-13 run")
    estimator = read_checkpoint(Path("models") / WEIGHTS["estimated"])
    if estimator["estimator"]["source_sha256"] != model_hashes["scalar"]:
        raise ValueError("Estimated control does not bind the scalar checkpoint")
    return dict(
        fits=len(runs),
        epochs_each=50,
        train_pairs=sum(not x["expanded"] for x in state["labels"]),
        train_views=len(state["labels"]),
        baseline_tensors_equal=len(shipped),
        original_cache=sha(old) if old.is_file() else None,
        supplement_sha256=sha(BANK),
        cache_sha256=cache_sha,
        total_training_seconds=sum(r["seconds"] for r in runs),
    )


def proposals(r, base, other, arm, seed, name, weights, *, samples=4):
    ids = cohort(r, name)
    ctrl = check_study(r, base, name, seed, ids, samples=samples)
    ref = check_study(r, other, name, seed, ids, samples=samples)
    if ctrl["checkpoint_sha256"] != JOINT_SHA or ref["checkpoint_sha256"] != weights.get(arm, JOINT_SHA):
        raise ValueError("Wrong flow")
    costs = Counter()
    radii = []
    receipt = []
    peak, rms = 0.0, 0.0
    for pid in ids:
        a, x = _read_run(base / pid)
        b, y = _read_run(other / pid)
        for plan, study in ((a, ctrl), (b, ref)):
            if (
                plan["source"]["screen_sha256"] != r.ledger[pid]["screen_sha256"]
                or plan["seed"] != parent_seed(seed, pid)
                or any(
                    plan[k] != v for k, v in study.items() if k not in ("seed", "cohort", "data", "parents")
                )
            ):
                raise ValueError("Wrong proposal plan")
        assert_matched(y["draws"], x["draws"])
        if len(x["draws"]) != samples:
            raise ValueError("Incorrect proposal budget")
        costs.update(probe_cost(b, y["draws"]))
        receipt.append(
            dict(
                parent=pid,
                baseline=sha(base / pid / "receipt.json"),
                conditioned=sha(other / pid / "receipt.json"),
            )
        )
        for u, v in zip(x["draws"], y["draws"], strict=True):
            if arm == "masked" and any(u[k] != v[k] for k in u):
                raise ValueError("Masked control changed a v1 field")
            if v["daughter_phonon_status"] != "unassessed" or v["network_evaluations"] != 8:
                raise ValueError("Unexpected proposal evidence")
            field = soft(v)
            rms = max(rms, float(soft_rms(field)))
            peak = max(peak, float(np.linalg.norm(field, axis=1).max()))
            if v.get("force_probe_evaluations", 0):
                radii.extend(v["probe_radii_angstrom"][0])
    if (
        rms > 0.250002
        or peak > 0.500002
        or len(radii) * 2 != costs["probes"]
        or any(not 0 < x <= 0.075 for x in radii)
    ):
        raise ValueError("Invalid caps or probe charges")
    stem = name if samples == 4 else f"{name}-single"
    save(OUT / f"receipts/{stem}-{arm}-s{seed}.json", receipt)
    return dict(
        cohort=name,
        alternative=arm,
        samples=samples,
        seed=seed,
        parents=len(ids),
        draws=samples * len(ids),
        matches=True,
        identical_all_v1_fields=arm == "masked" or arm == "v1",
        max_soft_rms=rms,
        max_soft_peak=peak,
        capped_probe_rays=sum(x < 0.075 for x in radii),
        **costs,
    )


def main(args):
    torch.set_num_threads(1)
    train, r = [release(k) for k in ("train", "validation")]
    if train.ledger.keys() & r.ledger.keys() or {x["formula_key"] for x in train.ledger.values()} & {
        x["formula_key"] for x in r.ledger.values()
    }:
        raise ValueError("Partition overlap")
    if sha(TACE) != TACE_SHA256 or sha(JOINT) != JOINT_SHA:
        raise ValueError("Unpinned baseline")
    hashes = {arm: sha(Path("models") / model) for arm, model in WEIGHTS.items()}
    stats = training(hashes)
    print(stats)
    records = []
    for name, arms, seeds, samples in (
        ("labeled", ("v1", "pes"), (29, 47, 83), 4),
        ("labeled", ("masked", "mixed", "estimated", "quartic"), (29,), 4),
        ("labeled", ("quartic", "mixed"), (47, 83), 4),
        ("unsolved", ("v1", "pes"), args.unsolved_seeds, 4),
        ("labeled", ("v1", "pes"), args.single_seeds, 1),
    ):
        for s in seeds:
            study = name if samples == 4 else "single"
            base = RES / study / "v1" / f"s{s}"
            for arm in arms:
                other = RES / ("controls" if arm == "masked" else study) / arm / f"s{s}"
                record = proposals(r, base, other, arm, s, name, hashes, samples=samples)
                print(study, arm, s, record["draws"], record["probes"])
                records.append(record)
    write_csv(OUT / "sampling.csv", records)
    info = dict(
        release=r.identity,
        shipped_joint=JOINT_SHA,
        selector=SELECTOR_SHA,
        tace=TACE_SHA256,
        runtime=load(RES / "labeled/v1/s29/study.json")["runtime"],
        training=stats,
        disjoint_train_validation_formulas=True,
        local_models=hashes,
        studies=records,
        cache_summaries={
            k: load(RES / (k + ".json")) for k in ("train", "scan-train", "val-archive", "val-scheduled")
        },
        upstream_code={k: sha(V1 / k) for k in SCRIPTS},
    )
    save(OUT / "provenance.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unsolved-seeds", type=int, nargs="+", default=[29])
    p.add_argument("--single-seeds", type=int, nargs="+", default=[])
    args = p.parse_args()
    if args.unsolved_seeds not in ([29], [29, 47]) or args.single_seeds not in ([], [29], [29, 47, 83]):
        p.error("Unexpected supplemental study seeds")
    main(args)
