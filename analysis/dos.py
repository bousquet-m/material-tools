#!/usr/bin/env python3
"""
dos.py -- electronic DOS from Quantum ESPRESSO dos.dat: load, Gaussian broaden,
ensemble average, energy shift. Importable-function interface.

    from dos import run, dataset_dos, load_dos, dos_figure
    ds = run({"a": "a/dos.dat", "c": "crys/dos.dat"}, sigma=0.025)
    # ds[label] -> (energy, dos_mean, dos_std, n_files)

Packaged from dos-qe.py and DOS-averager.py; methods kept as-is.

Assumptions / hardcoded defaults (all are arguments):
  - dos.dat columns (energy, dos[, idos]); only energy and dos are used.
  - sigma is Gaussian broadening in eV applied after averaging (0 = none),
    gaussian_filter1d with sigma/dE (uniform grid assumed).
  - ensemble averaging assumes a shared grid; files are interpolated onto the
    first grid if they differ.
  - shift subtracts a constant (eV) from energy.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from gofr import collect_files


def load_dos(path):
    """Return (energy, dos) from a QE dos.dat (ignores idos if present)."""
    data = np.loadtxt(str(path), unpack=True)
    return data[0], data[1]


def dataset_dos(path, pattern="dos.dat", sigma=0.0, shift=0.0):
    """Mean/std DOS for a dataset (file, glob, or dir), optionally broadened.
    Returns (energy, mean, std, n_files)."""
    files = collect_files(path, pattern)
    e0, d0 = load_dos(files[0])
    stack = [d0]
    for f in files[1:]:
        e, d = load_dos(f)
        if len(e) != len(e0) or not np.allclose(e, e0):
            d = np.interp(e0, e, d)
        stack.append(d)
    arr = np.vstack(stack)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) if arr.shape[0] > 1 else np.zeros_like(mean)
    energy = e0 - shift
    if sigma > 0:
        dE = energy[1] - energy[0]
        mean = gaussian_filter1d(mean, sigma=sigma / dE)
        if arr.shape[0] > 1:
            std = gaussian_filter1d(std, sigma=sigma / dE)
    return energy, mean, std, len(files)


def run(inputs, pattern="dos.dat", sigma=0.0, shift=0.0):
    """DOS for a dict {label: path}. Returns {label: (energy, mean, std, n)}."""
    return {label: dataset_dos(path, pattern, sigma, shift)
            for label, path in inputs.items()}


def dos_figure(datasets, edges=None, xlim=None):
    """Overlay DOS (with std band and optional VBM/CBM markers). Returns a Figure.

    edges: {label: (vbm, cbm)} in eV (either may be None).
    """
    import matplotlib.pyplot as plt

    edges = edges or {}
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
    return fig


def write_dat(path, label, energy, mean, std):
    with open(path, "w") as f:
        f.write(f"# DOS  dataset={label}\n")
        f.write(f"# {'energy[eV]':>14} {'dos_mean':>16} {'dos_std':>16}\n")
        for e, m, s in zip(energy, mean, std):
            f.write(f"  {e:>14.6f} {m:>16.6e} {s:>16.6e}\n")
    return path
