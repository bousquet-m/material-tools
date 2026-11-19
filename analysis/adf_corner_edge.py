#!/usr/bin/env python3
"""
adf_corner_edge.py -- M-X-M angular distribution split into corner-sharing vs
edge-sharing. Importable-function interface.

    from adf_corner_edge import run, compute_adf, adf_figure
    ds = run({"AIMD": "aimd/", "ML": "ml/"}, bridge="O", vertex="In", cell=(10.08,)*3)
    fig = adf_figure(ds, bridge="O", vertex="In")

For a bridge species X and vertex species M: each X records the M-X-M angles of
its coordinated M pairs, classified by shared-X count (1 = corner, >=2 = edge).

Assumptions / hardcoded defaults (all are arguments):
  - bridge and vertex are REQUIRED; nothing is inferred.
  - coordination is a single M-X distance cutoff `cutoff` (default 2.5 A) -- an
    APPROXIMATION (fixed cutoff, not Voronoi/smooth); corner vs edge is the
    shared-X threshold (==1 / >=2), which lumps face-sharing into edge.
  - angle histogram default range 60-180 deg in 60 bins.
  - cell from frame Lattice if present, else `cell` REQUIRED (no fallback box).
"""
import glob as globmod
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import iread
from ase.neighborlist import neighbor_list


def ensure_cell(atoms, cell):
    """Make the frame periodic (frame Lattice, else `cell`)."""
    if np.any(atoms.get_cell()):
        atoms.set_pbc(True)
        return
    if cell is None:
        raise ValueError("frame has no Lattice and cell= was not given")
    atoms.set_cell(cell)
    atoms.set_pbc(True)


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


def frame_angles(atoms, bridge, vertex, cutoff):
    """Return (corner_angles, edge_angles) lists for one frame."""
    i_idx, j_idx, D = neighbor_list("ijD", atoms, cutoff)
    sym = np.array(atoms.get_chemical_symbols())

    vertex_bridges = defaultdict(set)
    bridge_vertices = defaultdict(list)
    for k in range(len(i_idx)):
        a, b = int(i_idx[k]), int(j_idx[k])
        if sym[a] == vertex and sym[b] == bridge:
            vertex_bridges[a].add(b)
        if sym[a] == bridge and sym[b] == vertex:
            bridge_vertices[a].append((b, D[k]))

    corner, edge = [], []
    for x, mlist in bridge_vertices.items():
        for p in range(len(mlist)):
            for q in range(p + 1, len(mlist)):
                m_a, v_a = mlist[p]
                m_b, v_b = mlist[q]
                shared = len(vertex_bridges[m_a] & vertex_bridges[m_b])
                na, nb = np.linalg.norm(v_a), np.linalg.norm(v_b)
                if na == 0 or nb == 0:
                    continue
                cos = np.clip(np.dot(v_a, v_b) / (na * nb), -1.0, 1.0)
                ang = np.degrees(np.arccos(cos))
                if shared == 1:
                    corner.append(ang)
                elif shared >= 2:
                    edge.append(ang)
    return corner, edge


def _density_for_file(path, bridge, vertex, cell, cutoff, bins, angle_range, sample):
    c_counts = np.zeros(bins)
    e_counts = np.zeros(bins)
    edges = None
    n = 0
    for atoms in iread(str(path), index=slice(0, None, sample)):
        ensure_cell(atoms, cell)
        corner, edge = frame_angles(atoms, bridge, vertex, cutoff)
        ch, edges = np.histogram(corner, bins=bins, range=angle_range)
        eh, _ = np.histogram(edge, bins=bins, range=angle_range)
        c_counts += ch
        e_counts += eh
        n += 1
    if n == 0:
        raise RuntimeError(f"no frames read from {path}")
    x = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    c_den = c_counts / (c_counts.sum() * bw) if c_counts.sum() > 0 else np.zeros(bins)
    e_den = e_counts / (e_counts.sum() * bw) if e_counts.sum() > 0 else np.zeros(bins)
    return x, c_den, e_den


def _mean_std(curves):
    a = np.asarray(curves)
    return a.mean(axis=0), (a.std(axis=0) if a.shape[0] > 1 else np.zeros(a.shape[1]))


def compute_adf(path, bridge, vertex, cell=None, cutoff=2.5, bins=60,
                angle_range=(60.0, 180.0), sample=1, pattern="*.xyz"):
    """Corner/edge ADF for one dataset. Returns {'x', 'corner':(mean,std), 'edge':(mean,std)}."""
    if bridge == vertex:
        raise ValueError(
            f"bridge and vertex must be different species (got both = {bridge!r}); "
            "corner- vs edge-sharing counts shared BRIDGE atoms between two VERTEX "
            "atoms, which is meaningless for a single element.")
    files = collect_files(path, pattern)
    x = None
    cs, es = [], []
    for f in files:
        x, c, e = _density_for_file(f, bridge, vertex, cell, cutoff, bins,
                                    tuple(angle_range), sample)
        cs.append(c)
        es.append(e)
    return {"x": x, "corner": _mean_std(cs), "edge": _mean_std(es)}


def run(inputs, bridge, vertex, cell=None, cutoff=2.5, bins=60,
        angle_range=(60.0, 180.0), sample=1, pattern="*.xyz"):
    """Compute the corner/edge ADF for a dict {label: path}. Returns {label: dataset}."""
    return {
        label: compute_adf(path, bridge, vertex, cell, cutoff, bins,
                           angle_range, sample, pattern)
        for label, path in inputs.items()
    }


def adf_figure(datasets, bridge, vertex, angle_range=(60.0, 180.0)):
    """Overlay corner (solid) and edge (dashed) per dataset. Returns a Figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.tab10.colors
    for idx, (label, res) in enumerate(datasets.items()):
        c = colors[idx % len(colors)]
        x = res["x"]
        cm, cs = res["corner"]
        em, es = res["edge"]
        ax.plot(x, cm, color=c, ls="-", label=f"{label} corner")
        if np.any(cs):
            ax.fill_between(x, cm - cs, cm + cs, color=c, alpha=0.15)
        ax.plot(x, em, color=c, ls="--", label=f"{label} edge")
        if np.any(es):
            ax.fill_between(x, em - es, em + es, color=c, alpha=0.15)
    ax.set_xlim(angle_range)
    ax.set_xlabel("Angle (°)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{vertex}–{bridge}–{vertex} angular distribution (corner vs edge)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def write_dat(path, label, dataset, bridge, vertex):
    x = dataset["x"]
    with open(path, "w") as f:
        f.write(f"# {vertex}-{bridge}-{vertex} angular distribution  dataset={label}\n")
        f.write(f"# {'angle[deg]':>12} {'corner_density':>16} {'edge_density':>16}\n")
        for xi, c, e in zip(x, dataset["corner"][0], dataset["edge"][0]):
            f.write(f"  {xi:>12.4f} {c:>16.6e} {e:>16.6e}\n")
    return path
