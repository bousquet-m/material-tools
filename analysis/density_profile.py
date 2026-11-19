#!/usr/bin/env python3
"""
density_profile.py -- planar (1D) mass-density profile per species.
Importable-function interface.

    from density_profile import run, compute_profile, profile_figure
    ds = run({"slab": "traj.xyz"}, cell=(14.26, 14.26, 23.67), axis="z")
    # ds[label] -> {"z", "rho": {s: g/cm^3}, "ndens": {s: 1/A^3}, "total": g/cm^3}

Atom positions are histogrammed along one axis into slabs; each slab's average
atom count per frame -> mass density. Masses from ase.data, species from input.

Assumptions / hardcoded defaults (all are arguments):
  - cell from frame Lattice if present, else `cell` REQUIRED (orthorhombic);
    slab cross-section = product of the two non-profile axes.
  - positions wrapped into [range] along the axis (default 0..L_axis).
  - density = mass[g]/slab volume[cm^3] (amu->g 1.6605e-24, A->cm 1e-8); g/mL.
"""
import numpy as np
from ase.data import atomic_masses, atomic_numbers
from ase.io import iread

from gofr import collect_files, detect_species

AXIS = {"x": 0, "y": 1, "z": 2}
AMU_G = 1.6605e-24
A_CM = 1e-8


def box_lengths_orthorhombic(atoms):
    """Box lengths (Lx,Ly,Lz) for an orthorhombic frame; refuse tilted cells.

    Binning a Cartesian axis and dividing by Lx*Ly*Lz is only valid for an
    orthorhombic box; a triclinic cell would silently give wrong densities.
    """
    cellm = np.array(atoms.get_cell(), dtype=float)
    off = cellm - np.diag(np.diag(cellm))
    scale = max(1.0, float(np.abs(cellm).max()))
    if float(np.abs(off).max()) > 1e-6 * scale:
        raise ValueError(
            "density_profile assumes an ORTHORHOMBIC cell, but this frame's "
            f"Lattice has tilt components:\n{cellm}\n"
            "Binning a Cartesian axis is ill-defined for a triclinic box.")
    return atoms.get_cell().lengths()


def compute_profile(path, species=None, cell=None, axis="z", bins=100, rng=None,
                    sample=1, pattern="*.xyz"):
    """Per-species density profile for one dataset. Returns dict z/rho/ndens/total."""
    ax = AXIS[axis]
    files = collect_files(path, pattern)
    if species is None:
        species = detect_species(files)
    counts = {s: np.zeros(bins) for s in species}
    edges = None
    nfr = 0
    L = None
    for f in files:
        for atoms in iread(str(f), index=slice(0, None, sample)):
            if np.any(atoms.get_cell()):
                Lv = box_lengths_orthorhombic(atoms)
            elif cell is not None:
                Lv = np.asarray(cell, dtype=float)
            else:
                raise ValueError("frame has no Lattice and cell= not given")
            L = Lv
            lo, hi = (0.0, Lv[ax]) if rng is None else rng
            sym = np.array(atoms.get_chemical_symbols())
            z = atoms.get_positions()[:, ax]
            if rng is None:
                z = z % Lv[ax]
            for s in species:
                c, edges = np.histogram(z[sym == s], bins=bins, range=(lo, hi))
                counts[s] += c
            nfr += 1
    if nfr == 0:
        raise RuntimeError(f"no frames in {path}")

    centers = 0.5 * (edges[1:] + edges[:-1])
    slab = (edges[-1] - edges[0]) / bins
    other = [i for i in range(3) if i != ax]
    area = L[other[0]] * L[other[1]]
    vol_cm3 = area * slab * A_CM**3
    vol_A3 = area * slab

    rho, ndens = {}, {}
    for s in species:
        avg = counts[s] / nfr
        rho[s] = avg * atomic_masses[atomic_numbers[s]] * AMU_G / vol_cm3
        ndens[s] = avg / vol_A3
    total = np.sum([rho[s] for s in species], axis=0)
    return {"z": centers, "rho": rho, "ndens": ndens, "total": total, "species": species}


def run(inputs, species=None, cell=None, axis="z", bins=100, rng=None, sample=1,
        pattern="*.xyz"):
    """Density profile for a dict {label: path}. Returns {label: compute_profile(...)}."""
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    return {label: compute_profile(path, species, cell, axis, bins, rng, sample, pattern)
            for label, path in inputs.items()}


def profile_figure(results, species=None, axis="z"):
    """Overlay per-species rho(axis) across datasets. Returns a matplotlib Figure."""
    import matplotlib.pyplot as plt

    if species is None:
        species = next(iter(results.values()))["species"]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for di, (label, res) in enumerate(results.items()):
        for si, s in enumerate(species):
            ax.plot(res["z"], res["rho"][s],
                    color=colors[(di * len(species) + si) % 10], label=f"{label} {s}")
    ax.set_xlabel(f"{axis} (Å)")
    ax.set_ylabel(r"$\rho$ (g/cm$^3$)")
    ax.set_title("Planar mass-density profile")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def write_dat(path, label, res):
    species = res["species"]
    with open(path, "w") as f:
        f.write(f"# planar density profile  dataset={label}\n")
        hdr = f"{'z[A]':>10}" + "".join(f"{'rho_'+s+'[g/cc]':>16}" for s in species)
        hdr += "".join(f"{'n_'+s+'[1/A3]':>16}" for s in species) + f"{'rho_total':>14}"
        f.write("# " + hdr + "\n")
        for i in range(len(res["z"])):
            row = f"{res['z'][i]:>10.4f}"
            row += "".join(f"{res['rho'][s][i]:>16.6e}" for s in species)
            row += "".join(f"{res['ndens'][s][i]:>16.6e}" for s in species)
            row += f"{res['total'][i]:>14.6e}"
            f.write("  " + row + "\n")
    return path
