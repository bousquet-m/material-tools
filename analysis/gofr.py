#!/usr/bin/env python3
"""
gofr.py -- radial distribution function g(r) for one or more trajectories, with
every partial g_AB(r) and the total, species detected from the input.

Compares datasets by overlaying them (e.g. an ML trajectory vs an AIMD one). A
dataset may be a single trajectory file or a directory of them; when it holds
several files the curves are shown as mean +/- std across files.

    gofr.py --input AIMD=aimd/ --input ML=ml/ --cell 10.08 10.08 10.08
    gofr.py --input traj=dump.extxyz --rmax 6 --nbins 120

Species are read from the structures; all unique element pairs get a partial.
The total is g(r) = sum_ab c_a c_b g_ab(r) with c_a the number fraction.

Assumptions / hardcoded defaults (all overridable at the CLI):
  - The cell is read from each frame's Lattice if present; otherwise --cell is
    REQUIRED (no built-in fallback box). A version with an In2O3 default box
    lives in the separate In2O3-tools repo.
  - r_max default 6.0 A; keep it <= min(box)/2 or the normalization degrades.
  - --taper applies a cosine blend of g(r)->1 over the last 1.5 A before r_max.
    This is a COSMETIC APPROXIMATION (hides finite-box tail noise) and is OFF by
    default. Turn it on only to reproduce older tapered figures.
  - a directory input is matched NON-recursively against --pattern (default
    *.xyz), so stray trajectories in the same folder are not swept in. Pass a
    file path or a glob for full control.
"""
import argparse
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


def ensure_cell(atoms, cli_cell):
    """Make the frame periodic and return its volume.

    Uses the frame's own Lattice when present; otherwise SETS an orthorhombic
    --cell box (and pbc) on the atoms so neighbor_list sees periodic images --
    the volume used for normalization must match the box the neighbours use.
    """
    cell = atoms.get_cell()
    if np.any(cell):
        atoms.set_pbc(True)
        return float(atoms.get_volume())
    if cli_cell is None:
        raise SystemExit(
            "a frame has no Lattice and --cell was not given. Pass "
            "--cell Lx Ly Lz (orthorhombic box)."
        )
    atoms.set_cell(cli_cell)
    atoms.set_pbc(True)
    return float(cli_cell[0] * cli_cell[1] * cli_cell[2])


def pair_counts(atoms, species, r_max, nbins):
    """Histogram neighbor distances into per-pair counts for one frame.

    Same-species pairs are de-duplicated with i<j; cross pairs are counted once
    in the A->B direction. Returns {pair: counts}, edges, {species: N}.
    """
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
    if same_species:
        norm = 0.5 * N_a * (N_a - 1) * shell / volume
    else:
        norm = N_a * N_b * shell / volume
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(norm > 0, avg / norm, 0.0)
    return r, g


def gr_for_file(path, species, cli_cell, r_max, nbins, sample, taper):
    """Accumulate over all frames of one trajectory file -> dict of g_ab + total."""
    acc = None
    edges = None
    nsp_ref = None
    volume = None
    n = 0
    for atoms in iread(str(path), index=slice(0, None, sample)):
        volume = ensure_cell(atoms, cli_cell)
        counts, edges, nsp = pair_counts(atoms, species, r_max, nbins)
        if acc is None:
            acc = {k: np.zeros(nbins) for k in counts}
            nsp_ref = nsp
        for k, c in counts.items():
            acc[k] += c
        n += 1
    if n == 0:
        raise RuntimeError(f"no frames read from {path}")

    partials = {}
    r = None
    for (a, b), c in acc.items():
        r, g = partial_gr(c, edges, nsp_ref[a], nsp_ref[b], volume, n, a == b)
        if taper:
            g = taper_to_one(r, g, max(0.0, r_max - 1.5))
        partials[(a, b)] = g

    Ntot = sum(nsp_ref.values())
    conc = {s: nsp_ref[s] / Ntot for s in species}
    g_total = np.zeros_like(r)
    for (a, b), g in partials.items():
        w = conc[a] * conc[b] * (1 if a == b else 2)
        g_total += w * g
    return r, partials, g_total


def collect_files(path, pattern="*.xyz"):
    """A dataset path -> list of trajectory files.

    A file path is used as-is; a glob string is expanded; a directory is matched
    NON-recursively against `pattern` (so unrelated files nearby are not swept in).
    """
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


def detect_species(files, cli_cell, sample):
    """Union of element symbols across the first frame of each file."""
    sp = set()
    for f in files:
        for atoms in iread(str(f), index="0"):
            sp |= set(atoms.get_chemical_symbols())
            break
    return sorted(sp)


def mean_std(curves):
    a = np.asarray(curves)
    return a.mean(axis=0), (a.std(axis=0) if a.shape[0] > 1 else np.zeros(a.shape[1]))


def analyze_dataset(label, path, species, cli_cell, r_max, nbins, sample, taper,
                    pattern="*.xyz"):
    """Run every file in the dataset; return mean/std per partial and total."""
    files = collect_files(path, pattern)
    print(f"  [{label}] {len(files)} file(s)")
    r = None
    per_partial = {p: [] for p in combinations_with_replacement(species, 2)}
    totals = []
    for f in files:
        r, partials, g_total = gr_for_file(
            f, species, cli_cell, r_max, nbins, sample, taper)
        for k, g in partials.items():
            per_partial[k].append(g)
        totals.append(g_total)
    res = {"r": r, "partials": {}, "total": mean_std(totals)}
    for k, curves in per_partial.items():
        res["partials"][k] = mean_std(curves)
    return res


def write_dat(prefix, label, species, res):
    pairs = list(combinations_with_replacement(species, 2))
    r = res["r"]
    cols = [r, res["total"][0]] + [res["partials"][p][0] for p in pairs]
    names = ["r[A]", "g_total"] + [f"g_{a}{b}" for a, b in pairs]
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# g(r) dataset={label}  species={''.join(species)}\n")
        f.write("# " + " ".join(f"{n:>14}" for n in names) + "\n")
        for row in zip(*cols):
            f.write("  " + " ".join(f"{v:>14.6f}" for v in row) + "\n")
    print(f"  wrote {path}")


def plot_all(datasets, species, out=None):
    import matplotlib.pyplot as plt

    pairs = list(combinations_with_replacement(species, 2))
    panels = [("total", None)] + [("partial", p) for p in pairs]
    ncol = min(3, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow),
                             squeeze=False)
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
    p.add_argument("--cell", type=float, nargs=3, default=None, metavar=("LX", "LY", "LZ"),
                   help="orthorhombic box, required if frames carry no Lattice")
    p.add_argument("--rmax", type=float, default=6.0, help="max r (Å), default 6")
    p.add_argument("--nbins", type=int, default=120, help="radial bins, default 120")
    p.add_argument("--sample", type=int, default=1, help="frame stride, default 1")
    p.add_argument("--pattern", default="*.xyz",
                   help="glob for directory inputs, non-recursive (default *.xyz)")
    p.add_argument("--taper", action="store_true",
                   help="cosmetic cosine taper g(r)->1 near r_max (OFF by default)")
    p.add_argument("-o", "--out-prefix", default="gofr")
    p.add_argument("--save-fig", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    parsed = []
    for spec in args.input:
        if "=" not in spec:
            p.error(f"--input must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        parsed.append((label, path))

    all_files = [f for _, path in parsed for f in collect_files(path, args.pattern)]
    species = detect_species(all_files, args.cell, args.sample)
    print(f"species detected: {species}")

    datasets = {}
    for label, path in parsed:
        datasets[label] = analyze_dataset(
            label, path, species, args.cell, args.rmax, args.nbins,
            args.sample, args.taper, args.pattern)
        write_dat(args.out_prefix, label, species, datasets[label])

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, species, out=out)


if __name__ == "__main__":
    main()
