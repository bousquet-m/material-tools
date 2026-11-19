#!/usr/bin/env python3
"""Average energy + stdev per config_type from extxyz file(s).

Auto-detects every *energy* key found on the frame comment lines
(e.g. REF_energy, MACE_energy) and reports per-config_type stats.
Also reports per-atom energy, which is usually the more meaningful number.

Usage:
    python xyz_energy_stats.py data.xyz [more.xyz ...]
    python xyz_energy_stats.py data.xyz --keys REF_energy MACE_energy
    python xyz_energy_stats.py data.xyz --population   # population stdev (ddof=0)
"""
import re
import sys
import math
import argparse
from collections import defaultdict

# key=value pairs on the comment line: value is quoted ("..."), or non-space.
KV_RE = re.compile(r'(\S+?)=("[^"]*"|\S+)')


def parse_comment(line):
    info = {}
    for k, v in KV_RE.findall(line):
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1]
        info[k] = v
    return info


def iter_frames(fh):
    """Yield (natoms, info_dict) for each frame, skipping atom lines."""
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


def stdev(xs, population):
    n = len(xs)
    if n < 2:
        return None
    m = mean(xs)
    ss = sum((x - m) ** 2 for x in xs)
    return math.sqrt(ss / (n if population else n - 1))


def fmt(x):
    return "       —    " if x is None else f"{x:14.6f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="extxyz file(s)")
    ap.add_argument("--keys", nargs="+", default=None,
                    help="energy keys to report (default: auto-detect all *energy* keys)")
    ap.add_argument("--population", action="store_true",
                    help="use population stdev (ddof=0) instead of sample (ddof=1)")
    args = ap.parse_args()

    # data[key][config_type] -> list of (total_energy, per_atom_energy)
    data = defaultdict(lambda: defaultdict(list))
    detected = set()

    for path in args.files:
        with open(path) as fh:
            for natoms, info in iter_frames(fh):
                ctype = info.get("config_type", "<none>")
                wanted = args.keys or [k for k in info if "energy" in k.lower()]
                for key in wanted:
                    if key not in info:
                        continue
                    try:
                        e = float(info[key])
                    except ValueError:
                        continue
                    detected.add(key)
                    per_atom = e / natoms if natoms else float("nan")
                    data[key][ctype].append((e, per_atom))

    if not detected:
        sys.exit("No energy values found. Check --keys or the file format.")

    label = "population" if args.population else "sample"
    for key in sorted(detected):
        print(f"\n== {key} ==  (stdev: {label})")
        print(f"{'config_type':<18}{'n':>6}{'mean':>15}{'stdev':>15}"
              f"{'mean/atom':>15}{'stdev/atom':>15}")
        all_tot, all_pa = [], []
        for ctype in sorted(data[key]):
            rows = data[key][ctype]
            tot = [r[0] for r in rows]
            pa = [r[1] for r in rows]
            all_tot += tot
            all_pa += pa
            print(f"{ctype:<18}{len(rows):>6}{mean(tot):14.6f} "
                  f"{fmt(stdev(tot, args.population))} "
                  f"{mean(pa):14.6f} {fmt(stdev(pa, args.population))}")
        if len(data[key]) > 1:
            print(f"{'ALL':<18}{len(all_tot):>6}{mean(all_tot):14.6f} "
                  f"{fmt(stdev(all_tot, args.population))} "
                  f"{mean(all_pa):14.6f} {fmt(stdev(all_pa, args.population))}")


if __name__ == "__main__":
    main()
