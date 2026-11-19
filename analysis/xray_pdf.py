#!/usr/bin/env python3
"""
xray_pdf.py -- real-space X-ray PDF two ways. Importable-function interface.

    from xray_pdf import run, analyze, pdf_figure
    res = run({"amorph": "cells/"}, cell=(10.11,)*3)
    # res[label] -> {"r","G_rig","T_rig","G_pa","T_pa"}
    fig = pdf_figure(res)

  rigorous   : inverse FT of the X-ray interference k*i(k) (from structure_factor's
               ft method): G(r)=(2/pi) INT k*i(k) sin(kr) [Lorch] dk, T=G+4*pi*r*rho0.
  point-atom : Z-weighted approximation, w_ab=c_a c_b Z_a Z_b/<Z>^2, straight from
               the partial g_ab(r).

The point-atom curve is the APPROXIMATION; comparing it to the rigorous curve
shows the error of the Z-weighted shortcut. Companion to structure_factor.py.

Assumptions / hardcoded defaults (all are arguments):
  - cell from frame Lattice if present, else `cell` REQUIRED (no fallback box).
  - Z-weighting uses neutral-atom atomic numbers (ase.data) -- an approximation.
  - Lorch window ON by default for the inverse transform.
  - cm_set 'ion', normalization 'kn' defaults for the rigorous interference.
"""
import numpy as np
# numpy>=2 renamed trapz -> trapezoid; stay compatible with both.
_trapz = getattr(np, "trapezoid", np.trapz)
from ase.data import atomic_numbers
from ase.io import iread

from gofr import compute_gofr, collect_files, detect_species
from structure_factor import _combine, cromer_mann, partial_sk_from_gr


def inverse_ft_Gr(r, k, k_ik, lorch=True):
    """Reduced PDF G(r) = (2/pi) INT k*i(k) sin(kr) [Lorch] dk."""
    window = np.sinc(k / k[-1]) if lorch else np.ones_like(k)
    G = np.zeros_like(r)
    for i, rv in enumerate(r):
        if rv == 0:
            continue
        G[i] = (2.0 / np.pi) * _trapz(k_ik * np.sin(k * rv) * window, x=k)
    return G


def _species_counts_volume(path, cell, pattern):
    f0 = collect_files(path, pattern)[0]
    atoms = next(iter(iread(str(f0), index="0")))
    sym = np.array(atoms.get_chemical_symbols())
    if np.any(atoms.get_cell()):
        atoms.set_pbc(True)
        vol = float(atoms.get_volume())
    elif cell is not None:
        vol = float(cell[0] * cell[1] * cell[2])
    else:
        raise ValueError("frame has no Lattice and cell= not given")
    return {s: int(np.sum(sym == s)) for s in np.unique(sym)}, vol


def point_atom_Gr(r, partials, species, conc, rho0):
    """Z-weighted point-atom reduced PDF G_pa(r) and total T_pa(r)."""
    Z = {s: atomic_numbers[s] for s in species}
    Zavg = sum(conc[s] * Z[s] for s in species)
    g_pa = np.zeros_like(r)
    for a in species:
        for b in species:
            if a > b:
                continue
            w = conc[a] * conc[b] * Z[a] * Z[b] / Zavg**2 * (1 if a == b else 2)
            g_pa += w * partials[(a, b)][0]
    return 4.0 * np.pi * r * rho0 * (g_pa - 1.0), 4.0 * np.pi * r * rho0 * g_pa


def analyze(path, species, cell=None, pattern="*.xyz", r_max=7.0, nbins=200, sample=1,
            kmin=0.5, kmax=20.0, nk=400, lorch=True, normalization="kn", cm_set="ion"):
    """Both PDFs for one dataset. Returns {'r','G_rig','T_rig','G_pa','T_pa'}."""
    counts, vol = _species_counts_volume(path, cell, pattern)
    N = sum(counts.get(s, 0) for s in species)
    conc = {s: counts.get(s, 0) / N for s in species}
    rho0 = N / vol

    g = compute_gofr(path, species=species, cell=cell, r_max=r_max, nbins=nbins,
                     sample=sample, taper=False, pattern=pattern)
    r = g["r"]

    # k*i(k) from the partials computed ABOVE (no second g(r) pass); same maths
    # as structure_factor.compute_ft.
    k = np.linspace(kmin, kmax, nk)
    sk = {pair: partial_sk_from_gr(r, mean, rho0, k, lorch)
          for pair, (mean, _) in g["partials"].items()}
    f = {s: cromer_mann(s, k, cm_set) for s in species}
    kik = k * _combine(sk, species, conc, f, normalization)
    G_rig = inverse_ft_Gr(r, k, kik, lorch)
    T_rig = G_rig + 4.0 * np.pi * r * rho0
    G_pa, T_pa = point_atom_Gr(r, g["partials"], species, conc, rho0)
    return {"r": r, "G_rig": G_rig, "T_rig": T_rig, "G_pa": G_pa, "T_pa": T_pa}


def run(inputs, species=None, cell=None, pattern="*.xyz", r_max=None, nbins=200,
        sample=1, kmin=0.5, kmax=20.0, nk=400, lorch=True, normalization="kn", cm_set="ion"):
    """Both PDFs for a dict {label: path}. Returns {label: analyze(...)}."""
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    rmax = r_max if r_max is not None else (min(cell) / 2.0 if cell is not None else 7.0)
    return {label: analyze(path, species, cell, pattern, rmax, nbins, sample,
                           kmin, kmax, nk, lorch, normalization, cm_set)
            for label, path in inputs.items()}


def pdf_figure(results, exp=None):
    """Overlay G(r) and T(r), rigorous (solid) vs point-atom (dashed). Returns Figure."""
    import matplotlib.pyplot as plt

    fig, (axG, axT) = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.cm.tab10.colors
    for idx, (label, res) in enumerate(results.items()):
        c = colors[idx % len(colors)]
        axG.plot(res["r"], res["G_rig"], color=c, ls="-", label=f"{label} rigorous")
        axG.plot(res["r"], res["G_pa"], color=c, ls="--", label=f"{label} point-atom")
        axT.plot(res["r"], res["T_rig"], color=c, ls="-", label=f"{label} rigorous")
        axT.plot(res["r"], res["T_pa"], color=c, ls="--", label=f"{label} point-atom")
    if exp is not None:
        axT.plot(exp[0], exp[1], color="red", ls=":", lw=1.5, label="experiment")
    axG.axhline(0.0, color="gray", ls=":", lw=1)
    axG.set_xlabel("r (Å)"); axG.set_ylabel("G(r)"); axG.set_title("Reduced PDF G(r)")
    axT.set_xlabel("r (Å)"); axT.set_ylabel("T(r)"); axT.set_title("Total PDF T(r)")
    axG.legend(); axT.legend(); axG.grid(alpha=0.3); axT.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def write_dat(path, label, res):
    with open(path, "w") as f:
        f.write(f"# X-ray real-space PDF  dataset={label}\n")
        f.write(f"# {'r[A]':>12} {'G_rigorous':>14} {'G_pointatom':>14} "
                f"{'T_rigorous':>14} {'T_pointatom':>14}\n")
        for row in zip(res["r"], res["G_rig"], res["G_pa"], res["T_rig"], res["T_pa"]):
            f.write("  " + " ".join(f"{v:>12.6f}" for v in row) + "\n")
    return path
