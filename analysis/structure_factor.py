#!/usr/bin/env python3
"""
structure_factor.py -- X-ray interference function k*i(k) for one or more
trajectories, computed two ways, with datasets overlaid for comparison.

  direct : exact k-space sum over periodic k-vectors from the box (from positions)
  ft     : Fourier transform of the partial g_ab(r) (uses this repo's gofr)
  both   : both, plotted together

Physics (equations taken from x-ray_gr_two-ways.py and s(k)_final_compare.py):
  Cromer-Mann form factor   f_a(k) = c + sum_i a_i exp(-b_i (k/4pi)^2)
  partial S_ab(k) (ft)      = 1 + (4 pi rho0 / k) INT r (g_ab-1) sin(kr) [Lorch] dr
  interference numerator    = sum_ab c_a c_b f_a f_b (S_ab - 1)   (x2 for a!=b)
  normalization denom       ashcroft: <f^2> = sum_a c_a f_a^2
                            kn (Faber-Ziman): <f>^2 = (sum_a c_a f_a)^2
  direct                    I(k)=|sum_a f_a rho_a(k)|^2, rho_a=sum_j exp(-i k.r_j)
                            i(k) = (I/N - <f^2>) / denom
  output is k * i(k).

Species are read from the input; every pair contributes. Form-factor
coefficients are looked up per element (see CM_PARAMS) -- an element missing
from the table is a hard error, not a guess.

Assumptions / hardcoded defaults (all overridable at the CLI):
  - --cell is REQUIRED when frames carry no Lattice (no fallback box). The direct
    method treats the cell as orthorhombic (k = 2 pi n / L per axis).
  - --cm-set default 'ion' (In^3+ set); 'atom' for neutral. --normalization
    default 'ashcroft'; 'kn' for Faber-Ziman.
  - --lorch (sinc window) ON by default for the ft transform -- a truncation-
    ripple suppressant that mildly broadens features; turn off with --no-lorch.
  - k_max default 15 A^-1; direct cost grows as (k_max L)^3 * N * n_frames.
  - direct spherical binning offsets bin edges by dk/2 so degenerate k-shells
    fall at bin centers, not edges (the original split edge shells by rounding).
"""
import argparse
import sys

import numpy as np
# numpy>=2 renamed trapz -> trapezoid; stay compatible with both.
_trapz = getattr(np, "trapezoid", np.trapz)
from ase.io import iread, read

# reuse the repo's RDF backend for the ft method (same dir on sys.path)
from gofr import analyze_dataset, collect_files, detect_species

# --- Cromer-Mann X-ray form-factor coefficients (a[4], b[4], c) --------------
# VERIFIED from the reference scripts: In and O only. Add oxide cations
# (Sn, Zn, Ga, Cd, Ti, Al, Si, Sb, ...) from the International Tables Vol. C
# before using them -- do NOT guess coefficients.
CM_PARAMS = {
    "ion": {
        "In": ([19.1624, 18.5596, 4.2889, 3.4338], [0.5516, 12.3884, 42.6256, 102.8250], 3.5413),
        "O":  ([3.0485, 2.2868, 1.5463, 0.8670],   [13.2771, 5.7011, 0.3239, 32.9089],   0.2508),
    },
    "atom": {
        "In": ([19.1624, 14.1316, 6.7412, 4.2988], [1.5376, 11.2057, 59.8396, 0.4079],  4.6722),
        "O":  ([3.0485, 2.2868, 1.5463, 0.8670],   [13.2771, 5.7011, 0.3239, 32.9089],  0.2508),
    },
}


def cromer_mann(element, k, cm_set="ion"):
    """X-ray atomic form factor f(k), k in inverse Angstrom."""
    table = CM_PARAMS.get(cm_set)
    if table is None:
        raise SystemExit(f"--cm-set must be one of {list(CM_PARAMS)}, got {cm_set!r}")
    if element not in table:
        raise SystemExit(
            f"no Cromer-Mann coefficients for {element!r} in the {cm_set!r} set. "
            f"Add them to CM_PARAMS (International Tables Vol. C); present: "
            f"{sorted(table)}.")
    a, b, c = table[element]
    s = np.asarray(k, dtype=float) / (4.0 * np.pi)
    f = np.full_like(s, c, dtype=float)
    for i in range(4):
        f += a[i] * np.exp(-b[i] * s**2)
    return f


def species_counts_volume(path, cell, pattern):
    """(counts dict, volume) from the first frame of the first file in a dataset."""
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
    counts = {s: int(np.sum(sym == s)) for s in np.unique(sym)}
    return counts, vol


def _combine_partials(sk, species, conc, f, normalization):
    """Combine partial S_ab(k) + form factors into i(k) (shared by ft path)."""
    num = np.zeros_like(next(iter(sk.values())))
    for a in species:
        for b in species:
            if a > b:
                continue
            w = conc[a] * conc[b] * (1 if a == b else 2)
            num += w * f[a] * f[b] * (sk[(a, b)] - 1.0)
    if normalization == "ashcroft":
        denom = sum(conc[a] * f[a]**2 for a in species)          # <f^2>
    elif normalization == "kn":
        denom = sum(conc[a] * f[a] for a in species)**2          # <f>^2
    else:
        raise SystemExit(f"--normalization must be ashcroft|kn, got {normalization!r}")
    return num / denom


def partial_sk_from_gr(r, g, rho0, k_values, lorch):
    """Partial S(k) from one partial g(r) via radial FT (Lorch window optional)."""
    s_k = np.zeros_like(k_values)
    window = np.sinc(r / r[-1]) if lorch else np.ones_like(r)
    for i, k in enumerate(k_values):
        if k == 0:
            s_k[i] = 1.0
            continue
        s_k[i] = 1.0 + (4.0 * np.pi * rho0 / k) * _trapz(r * (g - 1.0) * np.sin(k * r) * window, x=r)
    return s_k


def compute_ft(path, species, cell, pattern, r_max, nbins, sample, k_values,
               lorch, normalization, cm_set):
    """k*i(k) via FT of partial g(r) (partials from this repo's gofr)."""
    counts, vol = species_counts_volume(path, cell, pattern)
    N = sum(counts.get(s, 0) for s in species)
    conc = {s: counts.get(s, 0) / N for s in species}
    rho0 = N / vol
    gofr = analyze_dataset("", path, species, cell, r_max, nbins, sample,
                           False, pattern)
    r = gofr["r"]
    sk = {pair: partial_sk_from_gr(r, mean, rho0, k_values, lorch)
          for pair, (mean, _) in gofr["partials"].items()}
    f = {s: cromer_mann(s, k_values, cm_set) for s in species}
    i_k = _combine_partials(sk, species, conc, f, normalization)
    return k_values, k_values * i_k


def compute_direct(path, species, cell, pattern, sample, k_max, normalization, cm_set):
    """k*i(k) by summing intensity over exact periodic k-vectors (from positions)."""
    files = collect_files(path, pattern)
    first = next(iter(iread(str(files[0]), index="0")))
    if np.any(first.get_cell()):
        L = first.get_cell().lengths()
    elif cell is not None:
        L = np.asarray(cell, dtype=float)
    else:
        raise SystemExit("frame has no Lattice and --cell not given")

    sym0 = np.array(first.get_chemical_symbols())
    idx = {s: np.where(sym0 == s)[0] for s in species}
    N = sum(len(idx[s]) for s in species)

    kmin = 2.0 * np.pi / L
    nmax = (k_max / kmin).astype(int) + 1
    ng = [np.arange(-n, n + 1) for n in nmax]
    nx, ny, nz = np.meshgrid(*ng, indexing="ij")
    kvec = np.stack([nx * kmin[0], ny * kmin[1], nz * kmin[2]], axis=-1).reshape(-1, 3)
    kmag = np.linalg.norm(kvec, axis=1)
    keep = (kmag > 0) & (kmag <= k_max)
    kvec, kmag = kvec[keep], kmag[keep]

    fmag = {s: cromer_mann(s, kmag, cm_set) for s in species}
    I_acc = np.zeros(len(kvec))
    nfr = 0
    for f in files:
        for frame in iread(str(f), index=slice(0, None, sample)):
            pos = frame.get_positions()
            A = np.zeros(len(kvec), dtype=complex)
            for s in species:
                if len(idx[s]) == 0:
                    continue
                rho = np.exp(-1j * (kvec @ pos[idx[s]].T)).sum(axis=1)
                A += fmag[s] * rho
            I_acc += np.real(A * np.conj(A))
            nfr += 1
    I_avg = I_acc / nfr

    # spherical binning. Edges are offset by dk/2 so the discrete cubic
    # k-magnitudes (|k| = kmin*sqrt(m)) fall at bin CENTERS, not on bin edges --
    # the original binned with edges at multiples of dk, where exactly-degenerate
    # shells (m=1,4,9,... -> kmin,2kmin,3kmin) sit on the edge and get split
    # nondeterministically by floating-point rounding. This offset removes that
    # artifact (a few hundred of ~60k vectors otherwise flip bins at ~1e-15).
    dk = float(np.min(kmin)) / 2.0
    bins = np.arange(dk / 2.0, k_max + dk, dk)
    kc = 0.5 * (bins[1:] + bins[:-1])
    which = np.digitize(kmag, bins) - 1
    Ib = np.array([I_avg[which == i].mean() if np.any(which == i) else np.nan
                   for i in range(len(kc))])
    good = ~np.isnan(Ib)
    kc, Ib = kc[good], Ib[good]

    conc = {s: len(idx[s]) / N for s in species}
    fb = {s: cromer_mann(s, kc, cm_set) for s in species}
    f_sq_avg = sum(conc[s] * fb[s]**2 for s in species)
    if normalization == "ashcroft":
        denom = f_sq_avg
    elif normalization == "kn":
        denom = sum(conc[s] * fb[s] for s in species)**2
    else:
        raise SystemExit(f"--normalization must be ashcroft|kn, got {normalization!r}")
    i_k = (Ib / N - f_sq_avg) / denom
    return kc, kc * i_k


def write_dat(prefix, label, method, k, kik):
    path = f"{prefix}_{label}_{method}.dat"
    with open(path, "w") as f:
        f.write(f"# X-ray interference  dataset={label}  method={method}\n")
        f.write(f"# {'k[1/A]':>14} {'k_i_k':>16}\n")
        for ki, v in zip(k, kik):
            f.write(f"  {ki:>14.6f} {v:>16.6e}\n")
    print(f"  wrote {path}")
    return path


def plot_all(curves, out=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    for idx, (name, (k, kik)) in enumerate(curves.items()):
        ls = "--" if name.endswith("direct") else "-"
        ax.plot(k, kik, color=colors[idx % len(colors)], ls=ls, lw=1.5, label=name)
    ax.axhline(0.0, color="black", lw=1, ls=":")
    ax.set_xlabel(r"$k$ (Å$^{-1}$)")
    ax.set_ylabel(r"$k\,i(k)$")
    ax.set_title("X-ray interference function")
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
    p.add_argument("--method", choices=["direct", "ft", "both"], default="both")
    p.add_argument("--cell", type=float, nargs=3, default=None, metavar=("LX", "LY", "LZ"),
                   help="orthorhombic box, required if frames carry no Lattice")
    p.add_argument("--cm-set", choices=["atom", "ion"], default="ion")
    p.add_argument("--normalization", choices=["ashcroft", "kn"], default="ashcroft")
    p.add_argument("--kmax", type=float, default=15.0)
    p.add_argument("--nk", type=int, default=300, help="ft k-grid points")
    p.add_argument("--kmin", type=float, default=0.5, help="ft k-grid start")
    p.add_argument("--nbins", type=int, default=200, help="g(r) bins for ft")
    p.add_argument("--rmax", type=float, default=None, help="ft g(r) r_max (default min(L)/2)")
    p.add_argument("--sample", type=int, default=1, help="frame stride")
    p.add_argument("--no-lorch", dest="lorch", action="store_false",
                   help="disable the ft Lorch window (on by default)")
    p.add_argument("--pattern", default="*.xyz")
    p.add_argument("-o", "--out-prefix", default="structure_factor")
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

    k_ft = np.linspace(args.kmin, args.kmax, args.nk)
    curves = {}
    for label, path in parsed:
        r_max = args.rmax
        if r_max is None and args.cell is not None:
            r_max = min(args.cell) / 2.0
        if args.method in ("ft", "both"):
            k, kik = compute_ft(path, species, args.cell, args.pattern, r_max or 7.0,
                                args.nbins, args.sample, k_ft, args.lorch,
                                args.normalization, args.cm_set)
            curves[f"{label} ft"] = (k, kik)
            write_dat(args.out_prefix, label, "ft", k, kik)
        if args.method in ("direct", "both"):
            print(f"  [{label}] direct k-space sum (this can be slow)...")
            k, kik = compute_direct(path, species, args.cell, args.pattern, args.sample,
                                    args.kmax, args.normalization, args.cm_set)
            curves[f"{label} direct"] = (k, kik)
            write_dat(args.out_prefix, label, "direct", k, kik)

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(curves, out=out)


if __name__ == "__main__":
    main()
