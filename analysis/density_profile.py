#!/usr/bin/env python3
"""
density_profile.py -- planar (1D) mass-density profile rho(axis) per species,
averaged over a trajectory. Useful for slabs, interfaces and films.

Atom positions are histogrammed along one axis into slabs; each slab's average
atom count per frame is converted to a mass density. Masses come from ase.data,
species from the input.

    density_profile.py --input slab=traj.xyz --cell 14.26 14.26 23.67 --axis z
    density_profile.py --input wet=wet/ --input dry=dry/ --cell 14.26 14.26 23.67

Output columns (.dat): bin center, then per-species rho [g/cm^3] and number
density [1/A^3], and the total mass density.

Assumptions / hardcoded defaults (all overridable at the CLI):
  - cell from frame Lattice if present, else --cell REQUIRED (orthorhombic). The
    slab cross-section is the product of the two non-profile axes.
  - positions are wrapped into [range] along the profile axis (default 0..L_axis).
  - density is mass [g] / slab volume [cm^3]; amu->g via 1.6605e-24, A->cm 1e-8.
    (matches the source script's g/mL convention.)
  - bins default 100; this is a histogram, so very fine bins get noisy.
"""
import argparse

import numpy as np
from ase.data import atomic_masses, atomic_numbers
from ase.io import iread

from gofr import collect_files, detect_species

AXIS = {"x": 0, "y": 1, "z": 2}
AMU_G = 1.6605e-24   # grams per amu
A_CM = 1e-8          # cm per angstrom


def box_lengths_orthorhombic(atoms):
    """Box lengths (Lx,Ly,Lz) for an orthorhombic frame; refuse tilted cells.

    Binning a Cartesian axis and dividing by Lx*Ly*Lz is only valid for an
    orthorhombic box. A tilted (triclinic) cell would silently give wrong
    densities, so it is rejected rather than approximated.
    """
    cellm = np.array(atoms.get_cell(), dtype=float)
    off = cellm - np.diag(np.diag(cellm))
    scale = max(1.0, float(np.abs(cellm).max()))
    if float(np.abs(off).max()) > 1e-6 * scale:
        raise SystemExit(
            "density_profile assumes an ORTHORHOMBIC cell, but this frame's "
            "Lattice has tilt (off-diagonal) components:\n"
            f"{cellm}\n"
            "Binning a Cartesian axis is ill-defined for a triclinic box. "
            "Re-wrap/transform the trajectory to an orthorhombic cell first.")
    return atoms.get_cell().lengths()


def profile_for_dataset(path, species, cell, axis, bins, rng, sample, pattern):
    """Average per-species count histogram along `axis` over all frames."""
    ax = AXIS[axis]
    files = collect_files(path, pattern)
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
                raise SystemExit("a frame has no Lattice and --cell was not given")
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
    lo, hi = edges[0], edges[-1]
    slab = (hi - lo) / bins
    other = [i for i in range(3) if i != ax]
    area = L[other[0]] * L[other[1]]
    vol_cm3 = area * slab * A_CM**3
    vol_A3 = area * slab

    rho = {}      # g/cm^3
    ndens = {}    # 1/A^3
    for s in species:
        avg = counts[s] / nfr
        mass_amu = atomic_masses[atomic_numbers[s]]
        rho[s] = avg * mass_amu * AMU_G / vol_cm3
        ndens[s] = avg / vol_A3
    total = np.sum([rho[s] for s in species], axis=0)
    return centers, rho, ndens, total


def write_dat(prefix, label, centers, rho, ndens, total, species):
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# planar density profile  dataset={label}\n")
        hdr = f"{'z[A]':>10}" + "".join(f"{'rho_'+s+'[g/cc]':>16}" for s in species)
        hdr += "".join(f"{'n_'+s+'[1/A3]':>16}" for s in species) + f"{'rho_total':>14}"
        f.write("# " + hdr + "\n")
        for i in range(len(centers)):
            row = f"{centers[i]:>10.4f}"
            row += "".join(f"{rho[s][i]:>16.6e}" for s in species)
            row += "".join(f"{ndens[s][i]:>16.6e}" for s in species)
            row += f"{total[i]:>14.6e}"
            f.write("  " + row + "\n")
    print(f"  wrote {path}")


def plot_all(datasets, species, axis, out=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for di, (label, (c, rho, nd, tot)) in enumerate(datasets.items()):
        for si, s in enumerate(species):
            ax.plot(c, rho[s], color=colors[(di * len(species) + si) % 10],
                    label=f"{label} {s}")
    ax.set_xlabel(f"{axis} (Å)")
    ax.set_ylabel(r"$\rho$ (g/cm$^3$)")
    ax.set_title("Planar mass-density profile")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"  wrote {out}")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--cell", type=float, nargs=3, default=None, metavar=("LX", "LY", "LZ"))
    p.add_argument("--axis", choices=["x", "y", "z"], default="z")
    p.add_argument("--bins", type=int, default=100)
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--sample", type=int, default=1)
    p.add_argument("--pattern", default="*.xyz")
    p.add_argument("-o", "--out-prefix", default="density_profile")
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

    rng = tuple(args.range) if args.range else None
    datasets = {}
    for label, path in parsed:
        c, rho, nd, tot = profile_for_dataset(path, species, args.cell, args.axis,
                                              args.bins, rng, args.sample, args.pattern)
        datasets[label] = (c, rho, nd, tot)
        write_dat(args.out_prefix, label, c, rho, nd, tot, species)

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, species, args.axis, out=out)


if __name__ == "__main__":
    main()
