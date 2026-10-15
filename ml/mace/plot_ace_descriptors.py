#!/usr/bin/env python3
"""
plot_ace_descriptors.py -- MACE/ACE descriptor embedding visualization (one
selector output). Importable-function interface.

    from plot_ace_descriptors import load_descriptor_matrix, pca_2d, read_labels, run
    res = run("descriptors.npy", "selected_configs.xyz", species=["In","O"])
    # res: {"Z","var_exp","ps_norms","species","labels","overlays"}

Input .npy is a 1-D object array of dicts (species -> 1D embedding vector).
PCA (SVD) / per-species norm / overlay logic kept from the original.
"""
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np


def load_descriptor_matrix(npy_path, species=None):
    """Load the selector .npy; return (records, X, species, dims, ps_norms)."""
    arr = np.load(Path(npy_path), allow_pickle=True)
    if not (isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1
            and all(isinstance(x, dict) for x in arr)):
        raise ValueError("expected 1-D object array of dicts (species -> 1D vector)")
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
    frames = read(Path(xyz_path), ":")
    for i in range(min(len(frames), N)):
        info = frames[i].info or {}
        lab = info.get(label_key) or info.get("config_type") or info.get("type") or "unknown"
        labels[i] = remap.get(str(lab), str(lab))
    return labels


def build_overlay_sets(labels, include, exclude=(), max_legend=20):
    """Group config indices by label for the ones matching `include` globs."""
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


def run(npy_path, xyz_path=None, species=None, scale_pca=False,
        overlay_include=None, overlay_exclude=("unknown",), max_overlay_legend=20):
    """Compute everything for one selector output. Returns a dict of arrays/labels."""
    records, X, species, dims, ps_norms = load_descriptor_matrix(npy_path, species)
    Z, var_exp = pca_2d(X, scale_pca)
    labels = read_labels(xyz_path, len(records), "config_type")
    overlays = build_overlay_sets(labels, overlay_include or set(),
                                  overlay_exclude or set(), max_overlay_legend)
    return {"Z": Z, "var_exp": var_exp, "ps_norms": ps_norms, "species": species,
            "dims": dims, "labels": labels, "overlays": overlays}
