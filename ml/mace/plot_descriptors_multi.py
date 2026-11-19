#!/usr/bin/env python3
"""
plot_descriptors_multi.py -- compare MACE/ACE descriptor embeddings across
multiple selector outputs on a common 2D PCA basis (PCA fit on the concatenation),
colored by dataset, with optional config_type overlays.

Packaged from plot_multiple_inputs_ace_descriptors.py: the settings block became
CLI arguments; the per-dataset load / concatenation / PCA / per-species-norm /
overlay logic is unchanged. The original's per-figure hardcoded axis limits were
dropped (dataset-specific).

    plot_descriptors_multi.py \
        --npy train.npy cand.npy --xyz train.xyz cand.xyz \
        --names train candidate --species In O

Each --npy is a 1-D object array of dicts (species -> 1D vector); --xyz are the
paired extxyz files (fewer/omitted are padded with None).
"""
import argparse
import sys
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*", "h", "8"]


def load_one(npy_path, xyz_path, species_ref, label_key="config_type"):
    """Load one dataset; return dict with X, labels, ps_norms, N, species, dims."""
    npy_path = Path(npy_path)
    if not npy_path.exists():
        sys.exit(f"[ERR] not found: {npy_path}")
    arr = np.load(npy_path, allow_pickle=True)
    if not (isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1
            and all(isinstance(x, dict) for x in arr)):
        sys.exit(f"[ERR] {npy_path} expected 1-D object array of dicts")
    records = [dict(x) for x in arr]
    species = list(species_ref) if species_ref else sorted(records[0].keys())
    X = np.stack([np.concatenate([np.asarray(r[s], float) for s in species]) for r in records])
    N = len(records)
    labels = ["unknown"] * N
    if xyz_path:
        from ase.io import read
        xp = Path(xyz_path)
        if not xp.exists():
            sys.exit(f"[ERR] extxyz not found: {xp}")
        frames = read(xp, ":")
        for i in range(min(len(frames), N)):
            info = frames[i].info or {}
            labels[i] = str(info.get(label_key) or info.get("config_type")
                            or info.get("type") or "unknown")
    ps_norms = np.empty((N, len(species)), float)
    for i, r in enumerate(records):
        for j, s in enumerate(species):
            ps_norms[i, j] = np.linalg.norm(np.asarray(r[s], float))
    return {"species": species, "X": X, "labels": np.array(labels, dtype=object),
            "ps_norms": ps_norms, "N": N,
            "dims": {s: np.asarray(records[0][s], float).size for s in species}}


def pca_2d(X, scale=False):
    Xc = X - X.mean(0, keepdims=True)
    if scale:
        Xc = Xc / (Xc.std(0, keepdims=True) + 1e-12)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    Z = U[:, :2] * S[:2]
    var = (S ** 2) / max(1, Xc.shape[0] - 1)
    return Z, var / (var.sum() + 1e-12)


def build_overlay_sets(labels, include, exclude=(), max_legend=20):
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


def load_all(npy_paths, xyz_paths, names, species, label_key="config_type"):
    """Load and concatenate all datasets. Returns the combined arrays + ds index."""
    if xyz_paths is None:
        xyz_paths = []
    xyz_paths = list(xyz_paths) + [None] * (len(npy_paths) - len(xyz_paths))
    names = names or [f"ds{k}" for k in range(len(npy_paths))]
    packs, species_master = [], (list(species) if species else None)
    for npy_str, xyz_str in zip(npy_paths, xyz_paths):
        pack = load_one(npy_str, xyz_str, species_master, label_key)
        packs.append(pack)
        if species_master is None:
            species_master = list(pack["species"])
        elif list(pack["species"]) != species_master:
            sys.exit("[ERR] species mismatch across datasets")
    X_all = np.vstack([p["X"] for p in packs])
    labels_all = np.concatenate([p["labels"] for p in packs])
    ps_all = np.vstack([p["ps_norms"] for p in packs])
    ds_all = np.concatenate([np.full(p["N"], i, int) for i, p in enumerate(packs)])
    return X_all, labels_all, ps_all, ds_all, species_master, names


def plot(Z, var_exp, ps_all, ds_all, names, species, overlays, save_prefix=None, show=True):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    if overlays:
        plt.scatter(Z[:, 0], Z[:, 1], s=6, alpha=0.20, label="_background_", zorder=1)
        for name, idx in overlays.items():
            plt.scatter(Z[idx, 0], Z[idx, 1], s=12, alpha=0.9, label=name, zorder=3)
    else:
        for i, name in enumerate(names):
            idx = ds_all == i
            if np.any(idx):
                plt.scatter(Z[idx, 0], Z[idx, 1], s=8, alpha=0.35, label=name,
                            marker=MARKERS[i % len(MARKERS)], zorder=1)
    plt.legend(frameon=False, markerscale=1.8, handletextpad=0.4, borderpad=0.2)
    plt.xlabel(f"PC1 ({var_exp[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({var_exp[1]*100:.1f}% var)")
    plt.title("Embedding space (PCA 2D) — multiple datasets")
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_pca_multi.png", dpi=200)

    if len(species) == 2:
        plt.figure(figsize=(7, 5))
        if overlays:
            plt.scatter(ps_all[:, 0], ps_all[:, 1], s=6, alpha=0.20, label="_background_", zorder=1)
            for name, idx in overlays.items():
                plt.scatter(ps_all[idx, 0], ps_all[idx, 1], s=12, alpha=0.9, label=name, zorder=3)
        else:
            for i, name in enumerate(names):
                idx = ds_all == i
                if np.any(idx):
                    plt.scatter(ps_all[idx, 0], ps_all[idx, 1], s=8, alpha=0.35, label=name,
                                marker=MARKERS[i % len(MARKERS)], zorder=1)
        plt.legend(frameon=False, markerscale=1.8, handletextpad=0.4, borderpad=0.2)
        plt.xlabel(f"||{species[0]}||")
        plt.ylabel(f"||{species[1]}||")
        plt.title("Per-species embedding norms — multiple datasets")
        plt.tight_layout()
        if save_prefix:
            plt.savefig(f"{save_prefix}_species_norms_multi.png", dpi=200)
    if show:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npy", nargs="+", required=True, help="selector descriptors .npy files")
    p.add_argument("--xyz", nargs="*", default=None, help="paired extxyz files (padded with None)")
    p.add_argument("--names", nargs="*", default=None, help="dataset names (default ds0, ds1, ...)")
    p.add_argument("--species", nargs="+", default=None)
    p.add_argument("--label-key", default="config_type")
    p.add_argument("--overlay-include", nargs="*", default=None, metavar="GLOB")
    p.add_argument("--overlay-exclude", nargs="*", default=[], metavar="GLOB")
    p.add_argument("--scale-pca", action="store_true")
    p.add_argument("--max-overlay-legend", type=int, default=20)
    p.add_argument("--save-prefix", default=None)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    if args.names and len(args.names) != len(args.npy):
        p.error("--names length must match --npy length")
    X_all, labels_all, ps_all, ds_all, species, names = load_all(
        args.npy, args.xyz, args.names, args.species, args.label_key)
    print(f"[INFO] {len(args.npy)} dataset(s), total N={X_all.shape[0]}, species={species}")
    Z, var_exp = pca_2d(X_all, args.scale_pca)
    overlays = build_overlay_sets(labels_all, args.overlay_include or set(),
                                  args.overlay_exclude or set(), args.max_overlay_legend)
    if not args.no_plot:
        plot(Z, var_exp, ps_all, ds_all, names, species, overlays, args.save_prefix)


if __name__ == "__main__":
    main()
