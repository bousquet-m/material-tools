#!/usr/bin/env python3
"""
dos.py -- plot/compare electronic density of states from Quantum ESPRESSO dos.dat
files, with optional Gaussian broadening, ensemble averaging, energy shift and
band-edge (VBM/CBM) markers.

Packaged from dos-qe.py (load + gaussian broaden + overlay) and DOS-averager.py
(mean +/- std over many snapshot dos.dat). Methods kept as-is; paths and the
one-off figure cells became CLI arguments.

    dos.py --input a=a/dos.dat --input c=crys/dos.dat --sigma 0.025 --xlim 5 15
    dos.py --input amorph=snapshots/ --pattern '*_dos_*.dat' --shift 8.27   # ensemble

A dataset PATH may be a dos.dat file, a glob, or a directory (matched against
--pattern); multiple files are averaged (mean +/- std) on a shared energy grid.

Assumptions / hardcoded defaults (all overridable at the CLI):
  - dos.dat is read as columns (energy, dos[, idos]); only energy and dos are used.
  - --sigma is a Gaussian broadening in eV applied AFTER averaging (0 = none),
    via gaussian_filter1d with sigma_eV/dE (assumes a uniform energy grid).
  - ensemble averaging assumes a shared energy grid; files are linearly
    interpolated onto the first file's grid if they differ (flagged on stderr).
  - --shift subtracts a constant (eV) from energy (e.g. align to a Fermi level).
"""
import argparse
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from gofr import collect_files  # file/glob/dir handling shared with the rest


def load_dos(path):
    """Return (energy, dos) from a QE dos.dat (ignores the idos column if present)."""
    data = np.loadtxt(str(path), unpack=True)
    return data[0], data[1]


def dataset_dos(path, pattern, sigma, shift):
    """Mean/std DOS for a dataset (file, glob, or dir of dos.dat), optionally broadened."""
    files = collect_files(path, pattern)
    e0, d0 = load_dos(files[0])
    dos_stack = [d0]
    for f in files[1:]:
        e, d = load_dos(f)
        if len(e) != len(e0) or not np.allclose(e, e0):
            print(f"  note: {f} grid differs; interpolating onto the first grid",
                  file=sys.stderr)
            d = np.interp(e0, e, d)
        dos_stack.append(d)
    arr = np.vstack(dos_stack)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)

    energy = e0 - shift
    if sigma > 0:
        dE = energy[1] - energy[0]
        mean = gaussian_filter1d(mean, sigma=sigma / dE)
        if arr.shape[0] > 1:
            std = gaussian_filter1d(std, sigma=sigma / dE)
    return energy, mean, std, len(files)


def write_dat(prefix, label, energy, mean, std):
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# DOS  dataset={label}\n")
        f.write(f"# {'energy[eV]':>14} {'dos_mean':>16} {'dos_std':>16}\n")
        for e, m, s in zip(energy, mean, std):
            f.write(f"  {e:>14.6f} {m:>16.6e} {s:>16.6e}\n")
    print(f"  wrote {path}")


def plot_all(datasets, edges, xlim, out=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10.colors
    for i, (label, (e, m, s, n)) in enumerate(datasets.items()):
        c = colors[i % 10]
        ax.plot(e, m, color=c, lw=1.5, label=f"{label}" + (f" (n={n})" if n > 1 else ""))
        if np.any(s):
            ax.fill_between(e, m - s, m + s, color=c, alpha=0.3)
        if label in edges:
            vbm, cbm = edges[label]
            if vbm is not None:
                ax.axvline(vbm, color=c, lw=1.2, ls=(0, (8, 10)))
            if cbm is not None:
                ax.axvline(cbm, color=c, lw=1.2, ls="--")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("DOS")
    ax.set_yticks([])
    if xlim:
        ax.set_xlim(*xlim)
    ax.legend()
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"  wrote {out}")
    else:
        plt.show()


def _parse_edges(items):
    """--vbm/--cbm entries 'LABEL=VALUE' -> {label: value}."""
    out = {}
    for it in items or []:
        label, val = it.split("=", 1)
        out[label] = float(val)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--pattern", default="dos.dat", help="glob for directory inputs")
    p.add_argument("--sigma", type=float, default=0.0, help="Gaussian broadening, eV (0=none)")
    p.add_argument("--shift", type=float, default=0.0, help="subtract this (eV) from energy")
    p.add_argument("--vbm", action="append", metavar="LABEL=EV", help="VBM marker per dataset")
    p.add_argument("--cbm", action="append", metavar="LABEL=EV", help="CBM marker per dataset")
    p.add_argument("--xlim", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("-o", "--out-prefix", default="dos")
    p.add_argument("--save-fig", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    vbm = _parse_edges(args.vbm)
    cbm = _parse_edges(args.cbm)
    edges = {lab: (vbm.get(lab), cbm.get(lab)) for lab in set(vbm) | set(cbm)}

    datasets = {}
    for spec in args.input:
        if "=" not in spec:
            p.error(f"--input must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        e, m, s, n = dataset_dos(path, args.pattern, args.sigma, args.shift)
        datasets[label] = (e, m, s, n)
        write_dat(args.out_prefix, label, e, m, s)

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, edges, tuple(args.xlim) if args.xlim else None, out=out)


if __name__ == "__main__":
    main()
