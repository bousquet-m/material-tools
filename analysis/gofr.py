#!/usr/bin/env python3
"""
gofr.py -- radial distribution function g(r) with every partial g_AB(r) and the
total, species detected from the input. Importable-function interface.

    from gofr import run, compute_gofr, gofr_figure
    datasets = run({"AIMD": "aimd/", "ML": "ml/"}, cell=(10.08,)*3)
    fig = gofr_figure(datasets, species=["In", "O"])

A dataset is a file, a glob, or a directory (matched non-recursively against
`pattern`, default *.xyz). Directories with several files give mean +/- std.

Assumptions / hardcoded defaults (all are arguments):
  - cell is read from each frame's Lattice if present; otherwise `cell` is
    REQUIRED (no built-in fallback box).
  - r_max default 6.0 A; keep <= min(box)/2 or normalization degrades.
  - `taper` (cosine blend g(r)->1 near r_max) is a COSMETIC APPROXIMATION and is
    OFF by default; enable only to reproduce older tapered figures.
"""
import glob as globmod
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from ase.io import iread
from ase.neighborlist import neighbor_list


def taper_to_one(r, gr, r_taper_start):
    """Cosine-blend g(r) toward 1.0 for r > r_taper_start (cosmetic; see docstring)."""
    out = np.copy(gr)
    mask = r > r_taper_start
    if np.any(mask) and r[-1] > r_taper_start:
        t = 0.5 * (1.0 - np.cos(np.pi * (r[mask] - r_taper_start) / (r[-1] - r_taper_start)))
        out[mask] = out[mask] * (1.0 - t) + 1.0 * t
    return out


def ensure_cell(atoms, cell):
    """Make the frame periodic and return its volume (frame Lattice, else `cell`)."""
    c = atoms.get_cell()
    if np.any(c):
        atoms.set_pbc(True)
        return float(atoms.get_volume())
    if cell is None:
        raise ValueError("frame has no Lattice and cell= was not given")
    atoms.set_cell(cell)
    atoms.set_pbc(True)
    return float(cell[0] * cell[1] * cell[2])


def pair_counts(atoms, species, r_max, nbins):
    """Histogram neighbor distances into per-pair counts for one frame."""
    i_idx, j_idx, d = neighbor_list("ijd", atoms, r_max)
    sym = np.array(atoms.get_chemical_symbols())
    counts, edges = {}, None
    for a, b in combinations_with_replacement(species, 2):
        if a == b:
            m = (sym[i_idx] == a) & (sym[j_idx] == a) & (i_idx < j_idx)
        else:
            m = (sym[i_idx] == a) & (sym[j_idx] == b)
        c, edges = np.histogram(d[m], bins=nbins, range=(0.0, r_max))
        counts[(a, b)] = c
    nsp = {s: int(np.sum(sym == s)) for s in species}
    return counts, edges, nsp


def partial_gr(counts, edges, N_a, N_b, volume, n_frames, same_species):
    """counts histogram -> partial g_ab(r) on bin centers."""
    r = 0.5 * (edges[:-1] + edges[1:])
    dr = edges[1] - edges[0]
    shell = 4.0 * np.pi * r**2 * dr
    avg = counts / n_frames
    norm = (0.5 * N_a * (N_a - 1) if same_species else N_a * N_b) * shell / volume
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(norm > 0, avg / norm, 0.0)
    return r, g


def gr_for_file(path, species, cell, r_max, nbins, sample, taper):
    """Accumulate over all frames of one trajectory file -> (r, partials, total)."""
    acc, edges, nsp_ref, volume, n = None, None, None, None, 0
    for atoms in iread(str(path), index=slice(0, None, sample)):
        volume = ensure_cell(atoms, cell)
        counts, edges, nsp = pair_counts(atoms, species, r_max, nbins)
        if acc is None:
            acc = {k: np.zeros(nbins) for k in counts}
            nsp_ref = nsp
        for k, c in counts.items():
            acc[k] += c
        n += 1
    if n == 0:
        raise RuntimeError(f"no frames read from {path}")

    partials, r = {}, None
    for (a, b), c in acc.items():
        r, g = partial_gr(c, edges, nsp_ref[a], nsp_ref[b], volume, n, a == b)
        partials[(a, b)] = taper_to_one(r, g, max(0.0, r_max - 1.5)) if taper else g

    Ntot = sum(nsp_ref.values())
    conc = {s: nsp_ref[s] / Ntot for s in species}
    g_total = np.zeros_like(r)
    for (a, b), g in partials.items():
        g_total += conc[a] * conc[b] * (1 if a == b else 2) * g
    return r, partials, g_total


def collect_files(path, pattern="*.xyz"):
    """A dataset path -> list of trajectory files (file, glob, or dir+pattern)."""
    p = Path(path)
    if p.is_file():
        return [p]
    if any(ch in str(path) for ch in "*?[") and not p.is_dir():
        files = sorted(Path(f) for f in globmod.glob(str(path)))
        if not files:
            raise ValueError(f"no files match glob: {path}")
        return files
    if p.is_dir():
        files = sorted(p.glob(pattern))
        if not files:
            raise ValueError(f"no files matching {pattern!r} in {path}")
        return files
    raise ValueError(f"input path not found: {path}")


def detect_species(files):
    """Union of element symbols across the first frame of each file."""
    sp = set()
    for f in files:
        for atoms in iread(str(f), index="0"):
            sp |= set(atoms.get_chemical_symbols())
            break
    return sorted(sp)


def _mean_std(curves):
    a = np.asarray(curves)
    return a.mean(axis=0), (a.std(axis=0) if a.shape[0] > 1 else np.zeros(a.shape[1]))


def compute_gofr(path, species=None, cell=None, r_max=6.0, nbins=120, sample=1,
                 taper=False, pattern="*.xyz"):
    """g(r) for one dataset. Returns {'r', 'partials': {(a,b):(mean,std)}, 'total':(mean,std)}."""
    files = collect_files(path, pattern)
    if species is None:
        species = detect_species(files)
    r = None
    per_partial = {p: [] for p in combinations_with_replacement(species, 2)}
    totals = []
    for f in files:
        r, partials, g_total = gr_for_file(f, species, cell, r_max, nbins, sample, taper)
        for k, g in partials.items():
            per_partial[k].append(g)
        totals.append(g_total)
    return {
        "r": r,
        "species": species,
        "partials": {k: _mean_std(v) for k, v in per_partial.items()},
        "total": _mean_std(totals),
    }


def run(inputs, species=None, cell=None, r_max=6.0, nbins=120, sample=1,
        taper=False, pattern="*.xyz"):
    """Compute g(r) for a dict {label: path}. Returns {label: dataset-dict}.

    Species are unified across all inputs so partials line up between datasets.
    """
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    return {
        label: compute_gofr(path, species, cell, r_max, nbins, sample, taper, pattern)
        for label, path in inputs.items()
    }


def gofr_figure(datasets, species=None):
    """Overlay total + every partial across datasets. Returns a matplotlib Figure."""
    import matplotlib.pyplot as plt

    if species is None:
        species = next(iter(datasets.values()))["species"]
    pairs = list(combinations_with_replacement(species, 2))
    panels = [("total", None)] + [("partial", p) for p in pairs]
    ncol = min(3, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow), squeeze=False)
    axes = axes.flatten()
    colors = plt.cm.tab10.colors
    for ax, (kind, pair) in zip(axes, panels):
        for idx, (label, res) in enumerate(datasets.items()):
            c = colors[idx % len(colors)]
            r = res["r"]
            m, s = res["total"] if kind == "total" else res["partials"][pair]
            ax.plot(r, m, color=c, label=label)
            if np.any(s):
                ax.fill_between(r, m - s, m + s, color=c, alpha=0.2)
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("g(r)")
        ax.set_title("total g(r)" if kind == "total" else f"g$_{{{pair[0]}-{pair[1]}}}$(r)")
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def write_dat(path, label, dataset):
    """Write r, total and all partials of one dataset as whitespace .dat."""
    species = dataset["species"]
    pairs = list(combinations_with_replacement(species, 2))
    r = dataset["r"]
    cols = [r, dataset["total"][0]] + [dataset["partials"][p][0] for p in pairs]
    names = ["r[A]", "g_total"] + [f"g_{a}{b}" for a, b in pairs]
    with open(path, "w") as f:
        f.write(f"# g(r) dataset={label}  species={''.join(species)}\n")
        f.write("# " + " ".join(f"{n:>14}" for n in names) + "\n")
        for row in zip(*cols):
            f.write("  " + " ".join(f"{v:>14.6f}" for v in row) + "\n")
    return path
