#!/usr/bin/env python3
"""Average energy + stdev per config_type from extxyz file(s). Importable functions.

    from config_avg import energy_stats
    data = energy_stats(["data.xyz"], keys=None, population=False)
    # data[key][config_type] -> list of (total_energy, per_atom_energy)

Auto-detects every *energy* key on the comment lines (REF_energy, MACE_energy, ...)
unless `keys` is given. Reads comment lines directly (no ASE), as in the original.
"""
import math
import re
from collections import defaultdict

KV_RE = re.compile(r'(\S+?)=("[^"]*"|\S+)')


def parse_comment(line):
    info = {}
    for k, v in KV_RE.findall(line):
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1]
        info[k] = v
    return info


def iter_frames(fh):
    """Yield (natoms, info_dict) per frame, skipping atom lines."""
    while True:
        head = fh.readline()
        if not head:
            break
        head = head.strip()
        if not head:
            continue
        try:
            natoms = int(head)
        except ValueError:
            raise ValueError(f"expected atom count, got {head!r}")
        info = parse_comment(fh.readline())
        for _ in range(natoms):
            fh.readline()
        yield natoms, info


def mean(xs):
    return sum(xs) / len(xs)


def stdev(xs, population=False):
    n = len(xs)
    if n < 2:
        return None
    m = mean(xs)
    ss = sum((x - m) ** 2 for x in xs)
    return math.sqrt(ss / (n if population else n - 1))


def energy_stats(files, keys=None, population=False):
    """Return data[key][config_type] -> list of (total_energy, per_atom_energy)."""
    data = defaultdict(lambda: defaultdict(list))
    for path in files:
        with open(path) as fh:
            for natoms, info in iter_frames(fh):
                ctype = info.get("config_type", "<none>")
                wanted = keys or [k for k in info if "energy" in k.lower()]
                for key in wanted:
                    if key not in info:
                        continue
                    try:
                        e = float(info[key])
                    except ValueError:
                        continue
                    per_atom = e / natoms if natoms else float("nan")
                    data[key][ctype].append((e, per_atom))
    return data
