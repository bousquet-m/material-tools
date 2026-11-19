#!/usr/bin/env python3
"""
plot_ace_descriptors.py -- visualize per-config MACE/ACE descriptor embeddings
from one selector output: a 2D PCA map and per-species embedding-norm scatter,
with optional overlay highlighting of chosen config_type labels.

Packaged from plot_ace_descriptors.py: the settings block became CLI arguments;
the loading / PCA (SVD) / per-species-norm / overlay logic is unchanged. The
original's per-figure hardcoded axis limits were dropped (they were specific to
one dataset); pass --save-prefix to write PNGs.

    plot_ace_descriptors.py --npy descriptors.npy --xyz selected_configs.xyz \
        --species In O --overlay-include 'a1011_*'

Input .npy is a 1-D object array of dicts (species -> 1D embedding vector), as
written by the selector; --xyz is the paired extxyz carrying config_type.
"""
import argparse
import sys
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np


def load_descriptor_matrix(npy_path, species=None):
    """Load the selector .npy; return (records, X, species, dims, ps_norms)."""
    p = Path(npy_path)
    if not p.exists():
        sys.exit(f"[ERR] not found: {p}")
    arr = np.load(p, allow_pickle=True)
    if not (isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1
            and all(isinstance(x, dict) for x in arr)):
        sys.exit("[ERR] expected 1-D object array of dicts (species -> 1D vector)")
    records = [dict(x) for x in arr]
    species = list(species) if species else sorted(records[0].keys())
    dims = {s: np.asarray(records[0][s], float).size for s in species}
    X = np.stack([np.concatenate([np.asarray(r[s], float) for s in species]) for r in records])
    ps_norms = np.empty((len(records), len(species)), float)
    for i, r in enumerate(records):
        for j, s in enumerate(species):
            ps_norms[i, j] = np.linalg.norm(np.asarray(r[s], float))
    return records, X, species, dims, ps_norms


def pca_2d(X, scale=False):
    """2D PCA via SVD; return (Z[N,2], var_exp)."""
    Xc = X - X.mean(0, keepdims=True)
    if scale:
        Xc = Xc / (Xc.std(0, keepdims=True) + 1e-12)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    Z = U[:, :2] * S[:2]
    var = (S ** 2) / max(1, Xc.shape[0] - 1)
    return Z, var / (var.sum() + 1e-12)


def read_labels(xyz_path, N, label_key="config_type", remap=None):
    """Per-config labels from the paired extxyz (padded to N with 'unknown')."""
    remap = remap or {}
    labels = ["unknown"] * N
    if not xyz_path:
        return labels
    from ase.io import read
    xp = Path(xyz_path)
    if not xp.exists():
        sys.exit(f"[ERR] extxyz not found: {xp}")
    frames = read(xp, ":")
    for i in range(min(len(frames), N)):
        info = frames[i].info or {}
        lab = info.get(label_key) or info.get("config_type") or info.get("type") or "unknown"
        labels[i] = remap.get(str(lab), str(lab))
    return labels


def build_overlay_sets(labels, include, exclude=(), max_legend=20):
    """Group config indices by label for the ones matching `include` glob patterns."""
    if not include:
        return {}
    tmp = defaultdict(list)
    for i, lab in enumerate(labels):
        if any(fnmatch(lab, p) for p in include) and not (exclude and any(fnmatch(lab, p) for p in exclude)):
            tmp[lab].append(i)
    cats = [c for c, idxs in sorted(tmp.items(), key=lambda kv: -len(kv[1])) if idxs]
    if len(cats) > max_legend:
        keep = set(cats[:max_legend - 1])
        out, other = {}, []
        for c in cats:
            (out.__setitem__(c, np.asarray(tmp[c], int)) if c in keep else other.extend(tmp[c]))
        if other:
            out["other (overlay)"] = np.asarray(other, int)
        return out
    return {c: np.asarray(tmp[c], int) for c in cats}


def plot(Z, var_exp, ps_norms, species, overlay_sets, save_prefix=None, show=True):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.scatter(Z[:, 0], Z[:, 1], s=6, alpha=0.20, label="_background_", zorder=1)
    for name, idx in overlay_sets.items():
        plt.scatter(Z[idx, 0], Z[idx, 1], s=10, alpha=0.9, label=name, zorder=3)
    if overlay_sets:
        plt.legend(frameon=False, markerscale=2, handletextpad=0.4, borderpad=0.2)
    plt.xlabel(f"PC1 ({var_exp[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({var_exp[1]*100:.1f}% var)")
    plt.title("Embedding space (PCA 2D) — all + overlay labels")
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_pca_overlays.png", dpi=200)

    plt.figure(figsize=(7, 5))
    if len(species) == 2:
        plt.scatter(ps_norms[:, 0], ps_norms[:, 1], s=6, alpha=0.20, label="_background_", zorder=1)
        for name, idx in overlay_sets.items():
            plt.scatter(ps_norms[idx, 0], ps_norms[idx, 1], s=10, alpha=0.9, label=name, zorder=3)
        if overlay_sets:
            plt.legend(frameon=False, markerscale=2, handletextpad=0.4, borderpad=0.2)
        plt.xlabel(f"||{species[0]}||")
        plt.ylabel(f"||{species[1]}||")
        plt.title("Per-species embedding norms — all + overlay labels")
    else:
        for j, s in enumerate(species):
            plt.plot(ps_norms[:, j], label=s, alpha=0.8)
        plt.xlabel("config index")
        plt.ylabel("||embedding|| per species")
        plt.title("Per-species embedding norms")
        plt.legend()
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_species_norms.png", dpi=200)
    if show:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npy", required=True, help="selector descriptors .npy")
    p.add_argument("--xyz", default=None, help="paired extxyz carrying config_type")
    p.add_argument("--species", nargs="+", default=None, help="species order (default: infer)")
    p.add_argument("--label-key", default="config_type")
    p.add_argument("--overlay-include", nargs="*", default=None, metavar="GLOB")
    p.add_argument("--overlay-exclude", nargs="*", default=["unknown"], metavar="GLOB")
    p.add_argument("--scale-pca", action="store_true", help="standardize before PCA")
    p.add_argument("--max-overlay-legend", type=int, default=20)
    p.add_argument("--save-prefix", default=None)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    records, X, species, dims, ps_norms = load_descriptor_matrix(args.npy, args.species)
    print(f"[INFO] N={len(records)}, species={species}, dims={dims}, X.shape={X.shape}")
    Z, var_exp = pca_2d(X, args.scale_pca)
    labels = read_labels(args.xyz, len(records), args.label_key)
    overlays = build_overlay_sets(labels, args.overlay_include or set(),
                                  args.overlay_exclude or set(), args.max_overlay_legend)
    if not args.no_plot:
        plot(Z, var_exp, ps_norms, species, overlays, args.save_prefix)


if __name__ == "__main__":
    main()
