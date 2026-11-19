#!/usr/bin/env python3
"""
xray_pdf.py -- real-space X-ray pair distribution: the reduced PDF G(r) and total
T(r), computed two ways and overlaid for comparison:

  rigorous    : inverse Fourier transform of the X-ray interference k*i(k)
                (k*i(k) from structure_factor's ft method), G(r)=(2/pi) INT
                k*i(k) sin(kr) [Lorch] dk, then T(r)=G(r)+4*pi*r*rho0.
  point-atom  : Z-weighted real-space approximation straight from the partials,
                w_ab = c_a c_b Z_a Z_b / <Z>^2, G_pa(r)=4*pi*r*rho0*(sum w_ab g_ab - 1).

The point-atom curve is the APPROXIMATION; the rigorous curve uses the full
k-dependent Cromer-Mann form factors. Comparing them shows the error of the
Z-weighted shortcut. Companion to structure_factor.py.

    xray_pdf.py --input amorph=cells/ --cell 10.11 10.11 10.11
    xray_pdf.py --input a=run.xyz --cell 10.11 10.11 10.11 --exp exp_pdf.dat

Assumptions / hardcoded defaults (all overridable at the CLI):
  - cell from frame Lattice if present, else --cell REQUIRED (no fallback box).
  - Z-weighting uses neutral-atom atomic numbers (ase.data) -- an approximation
    to the true k-dependent scattering (that is the whole point of the compare).
  - Lorch window ON by default for the inverse transform (--no-lorch to disable);
    truncation at --kmax leaves ripples without it.
  - cm-set 'ion', normalization 'kn' defaults for the rigorous interference
    (Faber-Ziman is the usual choice feeding a PDF).
"""
import argparse

import numpy as np
# numpy>=2 renamed trapz -> trapezoid; stay compatible with both.
_trapz = getattr(np, "trapezoid", np.trapz)
from ase.data import atomic_numbers
from ase.io import iread

from gofr import analyze_dataset, collect_files, detect_species
from structure_factor import _combine_partials, cromer_mann, partial_sk_from_gr


def inverse_ft_Gr(r, k, k_ik, lorch=True):
    """Reduced PDF G(r) = (2/pi) INT k*i(k) sin(kr) [Lorch] dk."""
    window = np.sinc(k / k[-1]) if lorch else np.ones_like(k)
    G = np.zeros_like(r)
    for i, rv in enumerate(r):
        if rv == 0:
            continue
        G[i] = (2.0 / np.pi) * _trapz(k_ik * np.sin(k * rv) * window, x=k)
    return G


def species_counts_volume(path, cell, pattern):
    f0 = collect_files(path, pattern)[0]
    atoms = next(iter(iread(str(f0), index="0")))
    sym = np.array(atoms.get_chemical_symbols())
    if np.any(atoms.get_cell()):
        atoms.set_pbc(True)
        vol = float(atoms.get_volume())
    elif cell is not None:
        vol = float(cell[0] * cell[1] * cell[2])
    else:
        raise SystemExit("frame has no Lattice and --cell not given")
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
    G_pa = 4.0 * np.pi * r * rho0 * (g_pa - 1.0)
    T_pa = 4.0 * np.pi * r * rho0 * g_pa
    return G_pa, T_pa


def analyze(path, species, cell, pattern, r_max, nbins, sample, kmin, kmax, nk,
            lorch, normalization, cm_set):
    counts, vol = species_counts_volume(path, cell, pattern)
    N = sum(counts.get(s, 0) for s in species)
    conc = {s: counts.get(s, 0) / N for s in species}
    rho0 = N / vol

    g = analyze_dataset("", path, species, cell, r_max, nbins, sample, False, pattern)
    r = g["r"]
    partials = g["partials"]

    # rigorous: k*i(k) from the partials computed ABOVE (no second g(r) pass),
    # then inverse FT -> G(r), T(r). Same maths as structure_factor.compute_ft.
    k = np.linspace(kmin, kmax, nk)
    sk = {pair: partial_sk_from_gr(r, mean, rho0, k, lorch)
          for pair, (mean, _) in partials.items()}
    f = {s: cromer_mann(s, k, cm_set) for s in species}
    kik = k * _combine_partials(sk, species, conc, f, normalization)
    G_rig = inverse_ft_Gr(r, k, kik, lorch)
    T_rig = G_rig + 4.0 * np.pi * r * rho0

    # point-atom Z-weighted approximation
    G_pa, T_pa = point_atom_Gr(r, partials, species, conc, rho0)

    return {"r": r, "G_rig": G_rig, "T_rig": T_rig, "G_pa": G_pa, "T_pa": T_pa}


def write_dat(prefix, label, res):
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# X-ray real-space PDF  dataset={label}\n")
        f.write(f"# {'r[A]':>12} {'G_rigorous':>14} {'G_pointatom':>14} "
                f"{'T_rigorous':>14} {'T_pointatom':>14}\n")
        for row in zip(res["r"], res["G_rig"], res["G_pa"], res["T_rig"], res["T_pa"]):
            f.write("  " + " ".join(f"{v:>12.6f}" for v in row) + "\n")
    print(f"  wrote {path}")


def plot_all(datasets, exp=None, out=None):
    import matplotlib.pyplot as plt

    fig, (axG, axT) = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.cm.tab10.colors
    for idx, (label, res) in enumerate(datasets.items()):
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
    p.add_argument("--cm-set", choices=["atom", "ion"], default="ion")
    p.add_argument("--normalization", choices=["ashcroft", "kn"], default="kn")
    p.add_argument("--kmin", type=float, default=0.5)
    p.add_argument("--kmax", type=float, default=20.0)
    p.add_argument("--nk", type=int, default=400)
    p.add_argument("--nbins", type=int, default=200, help="g(r) bins")
    p.add_argument("--rmax", type=float, default=None, help="g(r) r_max (default min(L)/2)")
    p.add_argument("--sample", type=int, default=1)
    p.add_argument("--no-lorch", dest="lorch", action="store_false")
    p.add_argument("--pattern", default="*.xyz")
    p.add_argument("--exp", default=None, help="experimental PDF .dat (2 cols: r, value) to overlay")
    p.add_argument("-o", "--out-prefix", default="xray_pdf")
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
    print(f"species detected: {species}  (cm_set={args.cm_set}, norm={args.normalization})")

    r_max = args.rmax
    if r_max is None and args.cell is not None:
        r_max = min(args.cell) / 2.0

    datasets = {}
    for label, path in parsed:
        datasets[label] = analyze(path, species, args.cell, args.pattern, r_max or 7.0,
                                  args.nbins, args.sample, args.kmin, args.kmax, args.nk,
                                  args.lorch, args.normalization, args.cm_set)
        write_dat(args.out_prefix, label, datasets[label])

    exp = None
    if args.exp:
        d = np.loadtxt(args.exp)
        exp = (d[:, 0], d[:, 1])

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, exp=exp, out=out)


if __name__ == "__main__":
    main()
