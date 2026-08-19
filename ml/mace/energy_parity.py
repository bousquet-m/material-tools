#!/usr/bin/env python3
"""
energy_parity.py -- per-atom total-energy parity between two sources (e.g. an ML
potential vs a DFT/AIMD reference). Importable-function interface.

Typical use in a notebook/script:

    from energy_parity import run, energies_per_atom, error_stats
    res = run("test.extxyz")                 # one file, two energy keys
    res = run(ref="aimd.extxyz", pred="ml.extxyz")   # two aligned files
    res["stats"], res["fig"]                 # dict of MAE/RMSE/max, matplotlib Figure

Energies are normalized to per-atom (energy / n_atoms) so different system sizes
compare directly.

Assumptions / hardcoded defaults (override via arguments):
  - default energy keys are MACE_energy (predicted) and REF_energy (reference);
    this is a MACE-output convention.
  - the two inputs are assumed aligned one-to-one (same configs, same order).
"""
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
    """MAE, RMSE, max abs error (same units as inputs) and count."""
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if ref.shape != pred.shape:
        raise ValueError(f"ref {ref.shape} and pred {pred.shape} must align one-to-one")
    d = pred - ref
    return {
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "max": float(np.max(np.abs(d))),
        "n": int(d.size),
    }


def parity_figure(ref, pred, stats=None, ref_label="reference", pred_label="prediction"):
    """Build and return a parity-plot matplotlib Figure (nothing is shown/saved)."""
    import matplotlib.pyplot as plt

    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if stats is None:
        stats = error_stats(ref, pred)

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
    return fig


def write_dat(path, ref, pred, config_types=None, stats=None,
              ref_label="ref", pred_label="pred"):
    """Write the per-config table as whitespace .dat (numeric cols first)."""
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if stats is None:
        stats = error_stats(ref, pred)
    if config_types is None:
        config_types = [""] * ref.size
    with open(path, "w") as f:
        f.write(f"# per-atom total energies and residual (n={stats['n']})\n")
        f.write(f"# MAE={1000*stats['mae']:.4f}  RMSE={1000*stats['rmse']:.4f}  "
                f"max={1000*stats['max']:.4f}  [meV/atom]\n")
        f.write(f"# {'idx':>6} {ref_label+'[eV/at]':>20} {pred_label+'[eV/at]':>20} "
                f"{'delta[meV/at]':>16}  config_type\n")
        for i, (ct, r, q) in enumerate(zip(config_types, ref, pred)):
            f.write(f"{i:>8} {r:>20.8f} {q:>20.8f} {1000*(q-r):>16.4f}  {ct}\n")
    return path


def run(input=None, ref=None, pred=None, ref_key="REF_energy", pred_key="MACE_energy",
        ref_label=None, pred_label=None, plot=True, dat_path=None):
    """Compute per-atom energies, stats, (optionally) a parity figure and .dat.

    Provide either `input` (one file with both keys) or `ref`+`pred` (two files).
    Returns a dict: ref, pred, config_types, stats, fig (or None).
    """
    if input is not None:
        r, cts = energies_per_atom(input, ref_key)
        q, _ = energies_per_atom(input, pred_key)
        rlabel = ref_label or ref_key
        plabel = pred_label or pred_key
    elif ref is not None and pred is not None:
        r, cts = energies_per_atom(ref, ref_key)
        q, _ = energies_per_atom(pred, pred_key)
        rlabel = ref_label or "reference"
        plabel = pred_label or "prediction"
    else:
        raise ValueError("give either input=, or both ref= and pred=")

    stats = error_stats(r, q)
    if dat_path:
        write_dat(dat_path, r, q, cts, stats, rlabel, plabel)
    fig = parity_figure(r, q, stats, rlabel, plabel) if plot else None
    return {"ref": r, "pred": q, "config_types": cts, "stats": stats, "fig": fig}
