"""Attach only the new, precomputed training probes to an unchanged v1 cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from pusher.artifacts import sha
from pusher_model.joint_flow import JOINT_SETTINGS
from pusher_model.tace_encoder import TACE_SHA256
from train_tace import save as save_pt

from .cache import load_cache
from .data import MANIFEST, ROOT
from .probes import PES_KEYS, SETTINGS
from .velocity import MIXED, probe_batch

BANK = ROOT / "features/train-probes.pt"
FORMAT = "pusher-joint-probe-bank-v1"
BASE = ("features", "groups", "bonds", "weights", "basis", "dual", "target", "weight")


def digest(tensors):
    h = hashlib.sha256()
    for key in sorted(tensors):
        x = tensors[key].detach().cpu().contiguous()
        h.update(json.dumps([key, str(x.dtype), list(x.shape)]).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def binding(cache):
    if (
        cache.get("split") != "train"
        or cache.get("folded") is not False
        or cache["data"]["manifest_sha256"] != MANIFEST
        or cache["settings"] != JOINT_SETTINGS
    ):
        raise ValueError("Expected the non-folded v1 training cache on the pinned release")
    labels = json.dumps(cache["labels"], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return dict(
        format=FORMAT,
        split="train",
        # The upstream training file includes unrelated aggregate counts.
        # Bind the actual release identity, as in the v1 Portfolio loader.
        data={
            k: cache["data"][k] for k in ("snapshot", "manifest_sha256", "index", "index_sha256", "physics")
        },
        joint_settings=JOINT_SETTINGS,
        settings=SETTINGS,
        tace_sha256=TACE_SHA256,
        rows=len(cache["labels"]),
        labels_sha256=hashlib.sha256(labels).hexdigest(),
        tensors_sha256=digest({k: cache["tensors"][k] for k in BASE}),
    )


def export(cache, out):
    source = load_cache(cache)
    tensors = {prefix + k: source["tensors"][prefix + k] for k in PES_KEYS for prefix in ("", "mix_")}
    payload = dict(
        binding=binding(source), source_sha256=sha(cache), bank_sha256=digest(tensors), tensors=tensors
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    save_pt(out, payload)
    print(out, payload["binding"]["rows"], "training views", sha(out))


def attach_probes(v1, variant="scaled_vector", path=BANK):
    """Return a new tensor dict, ready for v1 subset(). The original is left untouched."""
    expected = binding(v1)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["binding"] != expected or payload["bank_sha256"] != digest(payload["tensors"]):
        raise ValueError("Probe cache differs in row order, coordinates, training data or content")
    base = v1["tensors"]
    result = probe_batch(base, "masked")
    if variant == "masked":
        return result
    bank = probe_batch(payload["tensors"], variant)
    if set(bank) != set(PES_KEYS):
        raise ValueError("Unexpected probe keys")
    target = base["features"]
    result.update({k: v.to(target) for k, v in bank.items()})
    active = base["groups"].sum(-1) > 0
    if variant in MIXED:
        active = active.any(1, keepdim=True)
    if not torch.equal(active, result["pes_mask"].bool()):
        raise ValueError("Probe bank has incompatible active modes")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("results/train.pt"))
    p.add_argument("--out", type=Path, default=BANK)
    args = p.parse_args()
    export(args.cache, args.out)
