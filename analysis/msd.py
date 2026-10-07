#!/usr/bin/env python3
"""
msd.py -- per-species mean-squared displacement and self-diffusion.
Importable-function interface.

    from msd import run, msd_for_file, diffusion_coeff, msd_figure
    ds = run({"run": "traj.xyz"}, cell=(10.085,)*3, dt=0.001)
    # ds[label] -> (t, {species: msd_array})
    D, slope = diffusion_coeff(t, ds["run"][1]["O"], (0.2, 2.0), dim=3)

Single-origin MSD <|r(t)-r(0)|^2> with minimum-image unwrapping, averaged over
each species. A dataset is a file or a directory of independent trajectories
(their MSDs are averaged).

Assumptions / hardcoded defaults (all are arguments):
  - single time-origin MSD (not multi-origin) -- noisier at long t.
  - unwrapping assumes <half-box motion between consecutive, time-ordered frames.
  - cell from frame Lattice if present, else `cell` REQUIRED (orthorhombic).
  - D = slope/(2*dim) from a LINEAR fit over the chosen window (diffusive regime).
"""
import numpy as np
from ase.io import iread

from gofr import collect_files, detect_species


def _infer_time(atoms):
    info = atoms.info or {}
    for key, scale in (("time", 1.0), ("Time(ps)", 1.0), ("Time(fs)", 1e-3),
                       ("t_ps", 1.0), ("t_fs", 1e-3)):
        if key in info:
            try:
                return float(info[key]) * scale
            except Exception:
                pass
    return None


def msd_for_file(path, species, cell=None, dt=1.0):
    """Single-origin per-species MSD(t) for one trajectory file. Returns (t, {s: msd})."""
    reader = iread(str(path), index=":")
    first = next(reader, None)
    if first is None:
        raise RuntimeError(f"empty trajectory: {path}")

    def set_cell(atoms):
        if np.any(atoms.get_cell()):
            atoms.set_pbc(True)
        elif cell is not None:
            atoms.set_cell(np.diag(cell))
            atoms.set_pbc(True)
        else:
            raise ValueError("frame has no Lattice and cell= not given")

    set_cell(first)
    sym = np.array(first.get_chemical_symbols())
    idx = {s: np.where(sym == s)[0] for s in species}
    n = len(sym)
    cellm = np.array(first.get_cell())
    pbc_mask = np.array(first.get_pbc(), dtype=float)

    s_prev = first.get_scaled_positions(wrap=True)
    cum = np.zeros((n, 3))
    t0 = _infer_time(first) or 0.0
    times = [t0]
    msd = {s: [0.0] for s in species}

    fi = 0
    for atoms in reader:
        fi += 1
        set_cell(atoms)
        s_now = atoms.get_scaled_positions(wrap=True)
        ds = s_now - s_prev
        ds -= np.round(ds) * pbc_mask
        s_prev = s_now
        cum += ds @ cellm
        disp2 = np.einsum("ij,ij->i", cum, cum)
        t = _infer_time(atoms)
        times.append(t if t is not None else t0 + fi * dt)
        for s in species:
            msd[s].append(float(np.mean(disp2[idx[s]])) if len(idx[s]) else np.nan)

    t = np.asarray(times)
    order = np.argsort(t)
    return t[order], {s: np.asarray(msd[s])[order] for s in species}


def compute_msd(path, species=None, cell=None, dt=1.0, pattern="*.xyz"):
    """Average single-origin MSD(t) over all files in a dataset. Returns (t, {s: msd})."""
    files = collect_files(path, pattern)
    if species is None:
        species = detect_species(files)
    t_ref = None
    stacks = {s: [] for s in species}
    for f in files:
        t, msd = msd_for_file(f, species, cell, dt)
        if t_ref is None or len(t) < len(t_ref):
            t_ref = t
        for s in species:
            stacks[s].append(msd[s])
    m = len(t_ref)
    return t_ref, {s: np.mean(np.vstack([a[:m] for a in stacks[s]]), axis=0) for s in species}


def diffusion_coeff(t, msd, fit_range, dim=3):
    """D = slope/(2*dim) from a linear fit of MSD vs t over fit_range. Returns (D, slope)."""
    lo, hi = fit_range
    m = (t >= lo) & (t <= hi)
    if m.sum() < 2:
        return np.nan, np.nan
    slope, _ = np.polyfit(t[m], msd[m], 1)
    return slope / (2.0 * dim), slope


def run(inputs, species=None, cell=None, dt=1.0, pattern="*.xyz"):
    """MSD for a dict {label: path}. Returns {label: (t, {species: msd})}."""
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    return {label: compute_msd(path, species, cell, dt, pattern)
            for label, path in inputs.items()}


def msd_figure(datasets, species=None, time_label="ps"):
    """Overlay MSD(t); line per (dataset, species). Returns a matplotlib Figure."""
    import matplotlib.pyplot as plt

    if species is None:
        species = list(next(iter(datasets.values()))[1].keys())
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    for di, (label, (t, msd)) in enumerate(datasets.items()):
        for si, s in enumerate(species):
            ax.plot(t, msd[s], color=colors[di % 10],
                    ls=["-", "--", ":", "-."][si % 4], label=f"{label} {s}")
    ax.set_xlabel(f"time ({time_label})")
    ax.set_ylabel(r"$\langle|\Delta r(t)|^2\rangle$  (Å$^2$)")
    ax.set_title("Mean-squared displacement")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def write_dat(path, label, t, msd, species):
    with open(path, "w") as f:
        f.write(f"# per-species MSD  dataset={label}\n")
        f.write("# " + f"{'t':>12}" + "".join(f"{'MSD_'+s:>16}" for s in species) + "\n")
        for i in range(len(t)):
            f.write(f"  {t[i]:>12.6f}" + "".join(f"{msd[s][i]:>16.6f}" for s in species) + "\n")
    return path
