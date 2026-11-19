#!/usr/bin/env python3
"""
msd.py -- per-species mean-squared displacement <|r(t)-r(0)|^2> vs time, with an
optional Einstein-relation self-diffusion coefficient. One or more trajectories.

Positions are unwrapped with the minimum-image convention against the cell, so
atoms crossing periodic boundaries are tracked continuously. MSD is measured from
a single time origin (frame 0) and averaged over the atoms of each species. A
dataset may be a file or a directory of independent trajectories (their MSDs are
averaged).

    msd.py --input run=traj.xyz --cell 10.085 10.085 10.085 --dt 0.001
    msd.py --input ML=ml/ --input AIMD=aimd/ --cell 10.1 10.1 10.1 --dt 0.001 \
           --fit-range 0.2 2.0           # also report D per species

Assumptions / hardcoded defaults (all overridable at the CLI):
  - single time-origin MSD (not windowed/multi-origin) -- faithful to the source
    script; it is noisier at long t than a multi-origin average.
  - unwrapping assumes no atom moves more than half a box between consecutive
    frames (minimum-image). Frames must be in time order and closely spaced.
  - cell from frame Lattice if present, else --cell REQUIRED (orthorhombic). No
    fallback box.
  - --dt is the time per frame; used only if the frames carry no time metadata.
  - D (if --fit-range given) = slope / (2*dim) from a LINEAR fit over that time
    window; dim default 3. Picking the window is a judgement call -- choose the
    linear (diffusive) regime, not the early ballistic part.
"""
import argparse

import numpy as np
from ase.data import atomic_numbers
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


def msd_for_file(path, species, cell, dt, pattern=None):
    """Single-origin per-species MSD(t) for one trajectory file."""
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
            raise SystemExit("a frame has no Lattice and --cell was not given")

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


def analyze_dataset(path, species, cell, dt, pattern):
    """Average single-origin MSD(t) over all files in a dataset."""
    files = collect_files(path, pattern)
    t_ref = None
    stacks = {s: [] for s in species}
    for f in files:
        t, msd = msd_for_file(f, species, cell, dt)
        if t_ref is None:
            t_ref = t
        m = min(len(t_ref), len(t))
        t_ref = t_ref[:m]
        for s in species:
            stacks[s].append(msd[s][:m])
    return t_ref, {s: np.mean(np.vstack([a[:len(t_ref)] for a in stacks[s]]), axis=0)
                   for s in species}


def diffusion_coeff(t, msd, fit_range, dim=3):
    """D = slope/(2*dim) from a linear fit of MSD vs t over fit_range (t units)."""
    lo, hi = fit_range
    m = (t >= lo) & (t <= hi)
    if m.sum() < 2:
        return np.nan, np.nan
    slope, intercept = np.polyfit(t[m], msd[m], 1)
    return slope / (2.0 * dim), slope


def write_dat(prefix, label, t, msd, species):
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# per-species MSD  dataset={label}\n")
        f.write("# " + f"{'t':>12}" + "".join(f"{'MSD_'+s:>16}" for s in species) + "\n")
        for i in range(len(t)):
            f.write(f"  {t[i]:>12.6f}" + "".join(f"{msd[s][i]:>16.6f}" for s in species) + "\n")
    print(f"  wrote {path}")


def plot_all(datasets, species, time_label, out=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    for di, (label, (t, msd)) in enumerate(datasets.items()):
        for si, s in enumerate(species):
            ax.plot(t, msd[s], color=colors[di % 10],
                    ls=["-", "--", ":", "-."][si % 4],
                    label=f"{label} {s}")
    ax.set_xlabel(f"time ({time_label})")
    ax.set_ylabel(r"$\langle|\Delta r(t)|^2\rangle$  (Å$^2$)")
    ax.set_title("Mean-squared displacement")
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
    p.add_argument("--dt", type=float, default=1.0, help="time per frame (default 1.0)")
    p.add_argument("--time-label", default="ps")
    p.add_argument("--fit-range", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="fit D over this time window (Einstein relation)")
    p.add_argument("--dim", type=int, default=3, help="dimensionality for D (default 3)")
    p.add_argument("--pattern", default="*.xyz")
    p.add_argument("-o", "--out-prefix", default="msd")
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
    species = detect_species(all_files, args.cell, 1)
    print(f"species detected: {species}")

    datasets = {}
    for label, path in parsed:
        t, msd = analyze_dataset(path, species, args.cell, args.dt, args.pattern)
        datasets[label] = (t, msd)
        write_dat(args.out_prefix, label, t, msd, species)
        if args.fit_range:
            for s in species:
                D, slope = diffusion_coeff(t, msd[s], args.fit_range, args.dim)
                # Å^2/ps -> cm^2/s : 1 Å^2/ps = 1e-4 cm^2/s
                print(f"  [{label}] D({s}) = {D:.4f} Å²/{args.time_label}"
                      f"  ({D*1e-4:.3e} cm²/s if {args.time_label}=ps)")

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, species, args.time_label, out=out)


if __name__ == "__main__":
    main()
