#!/usr/bin/env python3
"""
plot_descriptors_multi.py -- compare MACE/ACE descriptor embeddings across
multiple selector outputs on a common PCA basis. Importable-function interface.

    from plot_descriptors_multi import run
    res = run(["train.npy","cand.npy"], ["train.xyz","cand.xyz"],
              names=["train","candidate"], species=["In","O"])
    # res: {"Z","var_exp","ps_all","ds_all","labels","species","names"}

PCA is fit on the concatenation of all datasets; logic kept from the original.
"""
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np


def load_one(npy_path, xyz_path, species_ref, label_key="config_type"):
    """Load one dataset; return dict with X, labels, ps_norms, N, species, dims."""
    arr = np.load(Path(npy_path), allow_pickle=True)
    if not (isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1
            and all(isinstance(x, dict) for x in arr)):
        raise ValueError(f"{npy_path}: expected 1-D object array of dicts")
    records = [dict(x) for x in arr]
    species = list(species_ref) if species_ref else sorted(records[0].keys())
    X = np.stack([np.concatenate([np.asarray(r[s], float) for s in species]) for r in records])
    N = len(records)
    labels = ["unknown"] * N
    if xyz_path:
        from ase.io import read
        frames = read(Path(xyz_path), ":")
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


def load_all(npy_paths, xyz_paths=None, names=None, species=None, label_key="config_type"):
    """Load and concatenate all datasets. Returns (X_all, labels_all, ps_all, ds_all, species, names)."""
    xyz_paths = list(xyz_paths or []) + [None] * (len(npy_paths) - len(xyz_paths or []))
    names = names or [f"ds{k}" for k in range(len(npy_paths))]
    packs, species_master = [], (list(species) if species else None)
    for npy_str, xyz_str in zip(npy_paths, xyz_paths):
        pack = load_one(npy_str, xyz_str, species_master, label_key)
        packs.append(pack)
        if species_master is None:
            species_master = list(pack["species"])
        elif list(pack["species"]) != species_master:
            raise ValueError("species mismatch across datasets")
    X_all = np.vstack([p["X"] for p in packs])
    labels_all = np.concatenate([p["labels"] for p in packs])
    ps_all = np.vstack([p["ps_norms"] for p in packs])
    ds_all = np.concatenate([np.full(p["N"], i, int) for i, p in enumerate(packs)])
    return X_all, labels_all, ps_all, ds_all, species_master, names


def run(npy_paths, xyz_paths=None, names=None, species=None, scale_pca=False,
        overlay_include=None, overlay_exclude=(), max_overlay_legend=20,
        label_key="config_type"):
    """Compute the common-basis PCA across datasets. Returns a dict of arrays."""
    X_all, labels_all, ps_all, ds_all, species, names = load_all(
        npy_paths, xyz_paths, names, species, label_key)
    Z, var_exp = pca_2d(X_all, scale_pca)
    overlays = build_overlay_sets(labels_all, overlay_include or set(),
                                  overlay_exclude or set(), max_overlay_legend)
    return {"Z": Z, "var_exp": var_exp, "ps_all": ps_all, "ds_all": ds_all,
            "labels": labels_all, "species": species, "names": names, "overlays": overlays}
