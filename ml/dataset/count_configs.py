#!/usr/bin/env python3
"""Count frames by config_type in an extxyz trajectory. Importable function.

    from count_configs import count_config_types
    counts = count_config_types("traj.extxyz")   # collections.Counter
"""
from collections import Counter

from ase.io import iread

CANDIDATE_KEYS = ["config_type", "config-type", "configType", "config"]


def get_type(info, preferred_key=None):
    """Best-effort config_type lookup from a frame's info dict."""
    keys = ([preferred_key] if preferred_key else []) + CANDIDATE_KEYS
    for k in keys:
        if k and k in info and info[k] is not None:
            return str(info[k])
    for k, v in info.items():
        if v is None:
            continue
        lk = k.lower()
        if "config" in lk and "type" in lk:
            return str(v)
    return "unknown"


def count_config_types(path, key=None):
    """Return a Counter of config_type -> number of frames."""
    counts = Counter()
    for atoms in iread(path, index=":"):
        counts[get_type(atoms.info, preferred_key=key)] += 1
    return counts
