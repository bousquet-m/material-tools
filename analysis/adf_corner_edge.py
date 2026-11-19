#!/usr/bin/env python3
"""
adf_corner_edge.py -- M-X-M angular distribution in a polyhedral network, split
into corner-sharing vs edge-sharing, for one or more trajectories.

For a bridge species X (e.g. O) and a vertex species M (e.g. In): every X looks
at the pairs of M atoms coordinated to it and records the M-X-M angle. The pair
is classified by how many bridge atoms the two M share -- 1 shared X is
corner-sharing, >= 2 is edge- (or face-) sharing. Datasets are overlaid to
compare (e.g. ML vs AIMD).

    adf_corner_edge.py --input AIMD=aimd/ --input ML=ml/ \
        --bridge O --vertex In --cell 10.08 10.08 10.08

Assumptions / hardcoded defaults (all overridable at the CLI):
  - --bridge and --vertex are REQUIRED; nothing is inferred from the structure.
  - coordination is defined by a single M-X distance cutoff --angle-cutoff
    (default 2.5 A). This is an APPROXIMATION -- a fixed cutoff, not a Voronoi or
    smooth coordination; it sets which M count as bonded to each X.
  - corner vs edge is the shared-X-count threshold (==1 corner, >=2 edge); this
    lumps face-sharing in with edge.
  - angle histogram default range 60-180 deg in 60 bins.
  - cell from frame Lattice if present, else --cell REQUIRED (no fallback box).
  - directory inputs are matched NON-recursively against --pattern (default *.xyz).
"""
import argparse
import glob as globmod
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import iread
from ase.neighborlist import neighbor_list


def ensure_cell(atoms, cli_cell):
    """Make the frame periodic (frame Lattice, else --cell); returns nothing useful."""
    if np.any(atoms.get_cell()):
        atoms.set_pbc(True)
        return
    if cli_cell is None:
        raise SystemExit("a frame has no Lattice and --cell was not given. "
                         "Pass --cell Lx Ly Lz.")
    atoms.set_cell(cli_cell)
    atoms.set_pbc(True)


def collect_files(path, pattern="*.xyz"):
    """A dataset path -> list of trajectory files (file, glob, or dir+pattern)."""
    p = Path(path)
    if p.is_file():
        return [p]
    if any(ch in str(path) for ch in "*?[") and not p.is_dir():
        files = sorted(Path(f) for f in globmod.glob(str(path)))
        if not files:
            raise SystemExit(f"no files match glob: {path}")
        return files
    if p.is_dir():
        files = sorted(p.glob(pattern))
        if not files:
            raise SystemExit(f"no files matching {pattern!r} in {path}")
        return files
    raise SystemExit(f"input path not found: {path}")


def frame_angles(atoms, bridge, vertex, cutoff):
    """Return (corner_angles, edge_angles) lists for one frame."""
    i_idx, j_idx, D = neighbor_list("ijD", atoms, cutoff)
    sym = np.array(atoms.get_chemical_symbols())

    vertex_bridges = defaultdict(set)     # vertex idx -> set of bridge neighbours
    bridge_vertices = defaultdict(list)   # bridge idx -> [(vertex idx, vec X->M)]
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


def density_for_file(path, bridge, vertex, cli_cell, cutoff, bins, angle_range, sample):
    """Accumulate angle counts over a file -> (x, corner_density, edge_density)."""
    c_counts = np.zeros(bins)
    e_counts = np.zeros(bins)
    edges = None
    n = 0
    for atoms in iread(str(path), index=slice(0, None, sample)):
        ensure_cell(atoms, cli_cell)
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


def analyze_dataset(label, path, bridge, vertex, cli_cell, cutoff, bins,
                    angle_range, sample, pattern):
    files = collect_files(path, pattern)
    print(f"  [{label}] {len(files)} file(s)")
    x = None
    cs, es = [], []
    for f in files:
        x, c, e = density_for_file(f, bridge, vertex, cli_cell, cutoff, bins,
                                   angle_range, sample)
        cs.append(c)
        es.append(e)
    return {"x": x, "corner": _mean_std(cs), "edge": _mean_std(es)}


def write_dat(prefix, label, res, bridge, vertex):
    x = res["x"]
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# {vertex}-{bridge}-{vertex} angular distribution  dataset={label}\n")
        f.write(f"# {'angle[deg]':>12} {'corner_density':>16} {'edge_density':>16}\n")
        for xi, c, e in zip(x, res["corner"][0], res["edge"][0]):
            f.write(f"  {xi:>12.4f} {c:>16.6e} {e:>16.6e}\n")
    print(f"  wrote {path}")


def plot_all(datasets, bridge, vertex, angle_range, out=None):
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
    if out:
        fig.savefig(out, dpi=200)
        print(f"  wrote {out}")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", action="append", required=True, metavar="LABEL=PATH",
                   help="dataset as LABEL=PATH (file or dir); repeatable")
    p.add_argument("--bridge", required=True, help="bridge/central species (e.g. O)")
    p.add_argument("--vertex", required=True, help="vertex species forming the angle (e.g. In)")
    p.add_argument("--cell", type=float, nargs=3, default=None, metavar=("LX", "LY", "LZ"),
                   help="orthorhombic box, required if frames carry no Lattice")
    p.add_argument("--angle-cutoff", type=float, default=2.5,
                   help="M-X bond cutoff defining coordination (Å, default 2.5)")
    p.add_argument("--angle-bins", type=int, default=60)
    p.add_argument("--angle-range", type=float, nargs=2, default=(60.0, 180.0),
                   metavar=("LO", "HI"))
    p.add_argument("--sample", type=int, default=1, help="frame stride, default 1")
    p.add_argument("--pattern", default="*.xyz",
                   help="glob for directory inputs, non-recursive (default *.xyz)")
    p.add_argument("-o", "--out-prefix", default="adf_corner_edge")
    p.add_argument("--save-fig", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    if args.bridge == args.vertex:
        p.error(
            f"--bridge and --vertex must be different species (got both = "
            f"{args.bridge!r}). Corner- vs edge-sharing is defined by how many "
            f"BRIDGE atoms two VERTEX atoms share, which is meaningless when "
            f"they are the same element. For a plain X-X-X bond-angle "
            f"distribution use a bond-angle tool instead.")

    angle_range = tuple(args.angle_range)
    datasets = {}
    for spec in args.input:
        if "=" not in spec:
            p.error(f"--input must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        datasets[label] = analyze_dataset(
            label, path, args.bridge, args.vertex, args.cell, args.angle_cutoff,
            args.angle_bins, angle_range, args.sample, args.pattern)
        write_dat(args.out_prefix, label, datasets[label], args.bridge, args.vertex)

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, args.bridge, args.vertex, angle_range, out=out)


if __name__ == "__main__":
    main()
