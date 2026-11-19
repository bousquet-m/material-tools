#!/usr/bin/env python3
"""
structure_factor.py -- X-ray interference function k*i(k), two ways.
Importable-function interface.

    from structure_factor import run, compute_direct, compute_ft, sk_figure
    res = run({"80atom": "cells/", "5120": "big/nvt.xyz"}, method="both",
              cell=(10.11,)*3, cm_set="ion", normalization="ashcroft")
    # res[label] -> {"k_direct","kik_direct","k_ft","kik_ft"} (present keys depend on method)
    fig = sk_figure(res)

Methods:
  direct : exact k-space sum over periodic k-vectors from positions.
  ft     : Fourier transform of the partial g_ab(r) (uses this repo's gofr).

Physics (from s(k)_final_compare.py and x-ray_gr_two-ways.py):
  f_a(k) = c + sum_i a_i exp(-b_i (k/4pi)^2)                  (Cromer-Mann)
  S_ab(k) = 1 + (4 pi rho0 / k) INT r (g_ab-1) sin(kr) [Lorch] dr
  numerator = sum_ab c_a c_b f_a f_b (S_ab - 1)   (x2 for a!=b)
  denom: ashcroft <f^2> = sum_a c_a f_a^2 ; kn (Faber-Ziman) <f>^2
  i(k) = numerator/denom (ft) or (I/N - <f^2>)/denom (direct); output k*i(k).

Assumptions / hardcoded defaults (all are arguments):
  - cell is read from a frame's Lattice if present, else `cell` is REQUIRED.
    The direct method treats the cell as orthorhombic (k = 2 pi n / L per axis).
  - cm_set default 'ion'; normalization default 'ashcroft'; Lorch window on.
  - form-factor coefficients are looked up per element (CM_PARAMS); a missing
    element is an error, not a guess. Verified for In, O.
  - direct spherical binning offsets bin edges by dk/2 so degenerate k-shells
    land at bin centers (avoids a float bin-edge split; see cli notes).
"""
import numpy as np
# numpy>=2 renamed trapz -> trapezoid; stay compatible with both.
_trapz = getattr(np, "trapezoid", np.trapz)
from ase.io import iread

from gofr import compute_gofr, collect_files, detect_species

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
        raise ValueError(f"cm_set must be one of {list(CM_PARAMS)}, got {cm_set!r}")
    if element not in table:
        raise ValueError(
            f"no Cromer-Mann coefficients for {element!r} in the {cm_set!r} set; "
            f"add them to CM_PARAMS (present: {sorted(table)})")
    a, b, c = table[element]
    s = np.asarray(k, dtype=float) / (4.0 * np.pi)
    f = np.full_like(s, c, dtype=float)
    for i in range(4):
        f += a[i] * np.exp(-b[i] * s**2)
    return f


def partial_sk_from_gr(r, g, rho0, k_values, lorch=True):
    """Partial S(k) from one partial g(r) via radial FT (Lorch window optional)."""
    s_k = np.zeros_like(k_values)
    window = np.sinc(r / r[-1]) if lorch else np.ones_like(r)
    for i, k in enumerate(k_values):
        if k == 0:
            s_k[i] = 1.0
            continue
        s_k[i] = 1.0 + (4.0 * np.pi * rho0 / k) * _trapz(r * (g - 1.0) * np.sin(k * r) * window, x=r)
    return s_k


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


def _combine(sk, species, conc, f, normalization):
    num = np.zeros_like(next(iter(sk.values())))
    for a in species:
        for b in species:
            if a > b:
                continue
            w = conc[a] * conc[b] * (1 if a == b else 2)
            num += w * f[a] * f[b] * (sk[(a, b)] - 1.0)
    if normalization == "ashcroft":
        denom = sum(conc[a] * f[a]**2 for a in species)
    elif normalization == "kn":
        denom = sum(conc[a] * f[a] for a in species)**2
    else:
        raise ValueError(f"normalization must be ashcroft|kn, got {normalization!r}")
    return num / denom


def compute_ft(path, species, cell=None, pattern="*.xyz", r_max=7.0, nbins=200,
               sample=1, k_values=None, lorch=True, normalization="ashcroft", cm_set="ion"):
    """k*i(k) via FT of partial g(r) (partials from this repo's gofr)."""
    if k_values is None:
        k_values = np.linspace(0.5, 15.0, 300)
    counts, vol = _species_counts_volume(path, cell, pattern)
    N = sum(counts.get(s, 0) for s in species)
    conc = {s: counts.get(s, 0) / N for s in species}
    rho0 = N / vol
    g = compute_gofr(path, species=species, cell=cell, r_max=r_max, nbins=nbins,
                     sample=sample, taper=False, pattern=pattern)
    r = g["r"]
    sk = {pair: partial_sk_from_gr(r, mean, rho0, k_values, lorch)
          for pair, (mean, _) in g["partials"].items()}
    f = {s: cromer_mann(s, k_values, cm_set) for s in species}
    return k_values, k_values * _combine(sk, species, conc, f, normalization)


def compute_direct(path, species, cell=None, pattern="*.xyz", sample=1, k_max=15.0,
                   normalization="ashcroft", cm_set="ion"):
    """k*i(k) by summing intensity over exact periodic k-vectors (from positions)."""
    files = collect_files(path, pattern)
    first = next(iter(iread(str(files[0]), index="0")))
    if np.any(first.get_cell()):
        L = first.get_cell().lengths()
    elif cell is not None:
        L = np.asarray(cell, dtype=float)
    else:
        raise ValueError("frame has no Lattice and cell= not given")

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
                A += fmag[s] * np.exp(-1j * (kvec @ pos[idx[s]].T)).sum(axis=1)
            I_acc += np.real(A * np.conj(A))
            nfr += 1
    I_avg = I_acc / nfr

    # offset edges by dk/2 so degenerate k-shells fall at bin centers (robust)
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
    denom = f_sq_avg if normalization == "ashcroft" else sum(conc[s] * fb[s] for s in species)**2
    return kc, kc * ((Ib / N - f_sq_avg) / denom)


def run(inputs, method="both", species=None, cell=None, pattern="*.xyz",
        r_max=None, nbins=200, sample=1, kmin=0.5, kmax=15.0, nk=300,
        lorch=True, normalization="ashcroft", cm_set="ion"):
    """k*i(k) for a dict {label: path}. Returns {label: {k_direct,kik_direct,k_ft,kik_ft}}."""
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    k_ft = np.linspace(kmin, kmax, nk)
    rmax = r_max if r_max is not None else (min(cell) / 2.0 if cell is not None else 7.0)
    out = {}
    for label, path in inputs.items():
        d = {}
        if method in ("ft", "both"):
            d["k_ft"], d["kik_ft"] = compute_ft(path, species, cell, pattern, rmax,
                                                 nbins, sample, k_ft, lorch,
                                                 normalization, cm_set)
        if method in ("direct", "both"):
            d["k_direct"], d["kik_direct"] = compute_direct(path, species, cell, pattern,
                                                            sample, kmax, normalization, cm_set)
        out[label] = d
    return out


def sk_figure(results):
    """Overlay k*i(k) for each dataset/method. Returns a matplotlib Figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    i = 0
    for label, d in results.items():
        if "kik_ft" in d:
            ax.plot(d["k_ft"], d["kik_ft"], color=colors[i % 10], ls="-", lw=1.5, label=f"{label} ft")
            i += 1
        if "kik_direct" in d:
            ax.plot(d["k_direct"], d["kik_direct"], color=colors[i % 10], ls="--", lw=1.5, label=f"{label} direct")
            i += 1
    ax.axhline(0.0, color="black", lw=1, ls=":")
    ax.set_xlabel(r"$k$ (Å$^{-1}$)")
    ax.set_ylabel(r"$k\,i(k)$")
    ax.set_title("X-ray interference function")
    ax.legend()
    fig.tight_layout()
    return fig


def write_dat(path, label, method, k, kik):
    with open(path, "w") as f:
        f.write(f"# X-ray interference  dataset={label}  method={method}\n")
        f.write(f"# {'k[1/A]':>14} {'k_i_k':>16}\n")
        for ki, v in zip(k, kik):
            f.write(f"  {ki:>14.6f} {v:>16.6e}\n")
    return path
