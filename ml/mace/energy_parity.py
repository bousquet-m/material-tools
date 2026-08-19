#!/usr/bin/env python3
"""
energy_parity.py -- compare per-atom total energies from two sources
(e.g. an ML potential vs a DFT/AIMD reference) as a parity plot with error stats.

Two input modes:
  1. One file carrying two energy keys (the common MLIP-validation case, where
     each config stores both the reference and the predicted energy):
        energy_parity.py --input test.extxyz
        energy_parity.py --input test.extxyz --ref-key REF_energy --pred-key MACE_energy
  2. Two files, aligned frame-by-frame (same configs, different method):
        energy_parity.py --ref aimd.extxyz --pred ml.extxyz

Energies are normalized to per-atom (energy / n_atoms) so systems of different
size are comparable. Reports MAE, RMSE and max abs error in meV/atom, writes a
per-config .dat table, and shows a parity scatter against the y=x line
(--no-plot skips the figure).

Assumptions / hardcoded defaults (override at the CLI):
  - default energy keys are MACE_energy (predicted) and REF_energy (reference);
    this is a MACE-output convention -- pass --pred-key/--ref-key for others.
  - the two inputs are assumed aligned one-to-one (same configs, same order).
"""
import argparse
import sys

import numpy as np
from ase.io import iread


def _get_energy(atoms, key):
    """Per-config total energy under `key` (info dict first, then calculator)."""
    if key in atoms.info:
        return float(atoms.info[key])
    if key.lower() == "energy":
        try:
            return float(atoms.get_potential_energy())
        except Exception:
            pass
    raise KeyError(key)


def energies_per_atom(path, key):
    """Return (values, config_types) of per-atom energy for every frame in `path`."""
    vals, cts = [], []
    for at in iread(path, index=":"):
        vals.append(_get_energy(at, key) / len(at))
        cts.append(at.info.get("config_type", ""))
    if not vals:
        raise RuntimeError(f"no frames read from {path}")
    return np.asarray(vals, dtype=float), cts


def error_stats(ref, pred):
    """MAE, RMSE, max abs error (same units as inputs)."""
    d = pred - ref
    return {
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "max": float(np.max(np.abs(d))),
        "n": int(d.size),
    }


def plot_parity(ref, pred, stats, ref_label, pred_label, out=None):
    import matplotlib.pyplot as plt

    lo = min(ref.min(), pred.min())
    hi = max(ref.max(), pred.max())
    pad = 0.02 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([lo, hi], [lo, hi], color="gray", lw=1, ls=":", zorder=0)
    ax.scatter(ref, pred, s=12, alpha=0.6, edgecolor="none")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{ref_label} (eV/atom)")
    ax.set_ylabel(f"{pred_label} (eV/atom)")
    ax.set_title(
        f"MAE {1000*stats['mae']:.2f} · RMSE {1000*stats['rmse']:.2f} "
        f"· max {1000*stats['max']:.2f} meV/atom  (n={stats['n']})"
    )
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"  wrote {out}")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="single file carrying both energy keys")
    p.add_argument("--ref", help="reference file (mode 2)")
    p.add_argument("--pred", help="prediction file (mode 2)")
    p.add_argument("--ref-key", default="REF_energy",
                   help="info key for the reference energy (default REF_energy)")
    p.add_argument("--pred-key", default="MACE_energy",
                   help="info key for the predicted energy (default MACE_energy)")
    p.add_argument("--ref-label", default=None, help="axis label for reference")
    p.add_argument("--pred-label", default=None, help="axis label for prediction")
    p.add_argument("-o", "--out-prefix", default="energy_parity",
                   help="prefix for the .dat (and .png if --save-fig)")
    p.add_argument("--save-fig", action="store_true",
                   help="save the figure to <prefix>.png instead of showing it")
    p.add_argument("--no-plot", action="store_true", help="skip the figure entirely")
    args = p.parse_args(argv)

    if args.input:
        ref, cts = energies_per_atom(args.input, args.ref_key)
        pred, _ = energies_per_atom(args.input, args.pred_key)
        rlabel = args.ref_label or args.ref_key
        plabel = args.pred_label or args.pred_key
    elif args.ref and args.pred:
        ref, cts = energies_per_atom(args.ref, args.ref_key)
        pred, _ = energies_per_atom(args.pred, args.pred_key)
        rlabel = args.ref_label or "reference"
        plabel = args.pred_label or "prediction"
    else:
        p.error("give either --input, or both --ref and --pred")

    if ref.shape != pred.shape:
        sys.exit(f"reference ({ref.size}) and prediction ({pred.size}) frame "
                 f"counts differ; they must be aligned one-to-one.")

    stats = error_stats(ref, pred)
    print(f"  n configs : {stats['n']}")
    print(f"  MAE       : {1000*stats['mae']:.3f} meV/atom")
    print(f"  RMSE      : {1000*stats['rmse']:.3f} meV/atom")
    print(f"  max |dE|  : {1000*stats['max']:.3f} meV/atom")

    dat_path = f"{args.out_prefix}.dat"
    with open(dat_path, "w") as f:
        f.write(f"# per-atom total energies and residual (n={stats['n']})\n")
        f.write(f"# MAE={1000*stats['mae']:.4f}  RMSE={1000*stats['rmse']:.4f}  "
                f"max={1000*stats['max']:.4f}  [meV/atom]\n")
        f.write(f"# {'idx':>6} {rlabel+'[eV/at]':>20} {plabel+'[eV/at]':>20} "
                f"{'delta[meV/at]':>16}  config_type\n")
        for i, (ct, r, q) in enumerate(zip(cts, ref, pred)):
            f.write(f"{i:>8} {r:>20.8f} {q:>20.8f} {1000*(q-r):>16.4f}  {ct}\n")
    print(f"  wrote {dat_path}")

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_parity(ref, pred, stats, rlabel, plabel, out=out)


if __name__ == "__main__":
    main()
