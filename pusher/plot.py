"""Headless plots from stored harmonic evidence, separate from the grid decisions."""

import numpy as np
from matplotlib.figure import Figure

from .artifacts import load, serialize, sha
from .physics import POLICY, atoms, fd, force_matrix


def _bands(ax, rec, raw, size):
    """Use the verified structure's Bravais path and the largest measured force lattice."""
    g = rec["geometry"]
    a = atoms(g)
    ph = fd._phonon(g, a.get_masses(), force_matrix(rec, size), POLICY)
    with np.load(raw, allow_pickle=False) as ar:
        ph.force_constants = ar["compact_fc_conditioned_ev_a2"].copy()
    try:
        path = a.cell.bandpath(npoints=180)
        x, ticks, labels = path.get_linear_kpoint_axis()
        caption = "ASE Bravais path"
    except (RuntimeError, ValueError, AssertionError):
        # Extremely skew cells can defeat Bravais identification. Label the
        # fractional endpoints explicitly instead of guessing symmetry labels.
        path = a.cell.bandpath(
            "GABCG",
            special_points={
                "G": [0, 0, 0],
                "A": [0.5, 0, 0],
                "B": [0.5, 0.5, 0],
                "C": [0.5, 0.5, 0.5],
            },
            npoints=180,
        )
        x, ticks, _ = path.get_linear_kpoint_axis()
        labels = ["Γ", "(½,0,0)", "(½,½,0)", "(½,½,½)", "Γ"]
        caption = "fractional coordinates"
    chunk = fd.qpoint_chunk(3 * len(a))
    freq = np.concatenate(
        [ph.run_qpoints(path.kpts[i : i + chunk]).frequencies for i in range(0, len(path.kpts), chunk)]
    )
    # A zero-length segment separates two disconnected path sections.
    cuts = np.flatnonzero(np.diff(x) == 0) + 1
    for indices in np.split(np.arange(len(x)), cuts):
        ax.plot(x[indices], freq[indices], color="#136b80", lw=0.85, alpha=0.86)
    axis = {}
    for tick, label in zip(ticks, labels, strict=True):
        axis.setdefault(tick, []).append("Γ" if label == "G" else label)
    ax.set_xticks(list(axis), ["|".join(names) for names in axis.values()])
    ax.set_xlim(0, x[-1])
    ax.set_xlabel(f"Wave vector  ·  {caption}  ·  {size}×{size}×{size} force lattice")


def plot_phonons(folder, rec, row, path):
    fig = Figure(figsize=(8.4, 4.6), layout="constrained")
    ax = fig.subplots()
    parent = row["structure"] == "parent"
    measurement = load(folder / ("screen.json" if parent else "verification.json"))
    if parent and not (folder / "relaxed.json").exists():
        # Imported screens do not contain the full signed-force archive.
        spectrum = folder / "spectrum.npz"
        if sha(spectrum) != measurement["spectrum_sha256"]:
            raise ValueError("Parent spectrum checksum mismatch")
        with np.load(spectrum, allow_pickle=False) as ar:
            freq = ar["mesh_0_frequencies_thz"]
            weights = np.repeat(ar["mesh_0_weights"], freq.shape[1])
        ax.hist(freq.ravel(), weights=weights, bins=56, orientation="horizontal", color="#136b80")
        ax.set_xlabel("Weighted mode count  ·  8×8×8 conditioning mesh")
    else:
        cell = measurement["cells"][-1]
        size = cell["force_cell"]
        raw = folder / f"fc{size}/raw.npz"
        if sha(raw) != cell["ifc_sha256"]:
            raise ValueError(f"Force constants changed at {raw}")
        _bands(ax, rec, raw, size)
    ax.set_ylabel("Signed frequency (THz)")
    ax.grid(color="#dde3e9", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="#b33e26", lw=1, ls="--")
    if ax.dataLim.ymin < -1e-5:
        limits = ax.get_ylim()
        ax.axhspan(limits[0], 0, color="#ffebe5", zorder=-2)
        ax.set_ylim(limits)
    atoms_label = "atom" if row["atoms"] == 1 else "atoms"
    title = f"{row['structure']}   /   {row['space_group'] or '—'}   /   {row['atoms']} {atoms_label}"
    ax.set_title(title, loc="left", fontweight="bold", color="#19354a", pad=14)
    ax.set_title(f"Grid minimum  {row['min_frequency_thz']:+.4f} THz", loc="right", fontsize=10, pad=14)
    serialize(path, lambda f: fig.savefig(f, format="png", dpi=160))
