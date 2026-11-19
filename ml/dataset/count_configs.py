#!/usr/bin/env python3
"""
Count frames by config_type in an extxyz trajectory.

Usage:
  python count_config_types.py path/to/trajectory.extxyz
  python count_config_types.py traj.extxyz --only a10_cool
  python count_config_types.py traj.extxyz --key config_type
"""

import argparse
from collections import Counter
from ase.io import iread

CANDIDATE_KEYS = ["config_type", "config-type", "configType", "config"]

def get_type(info, preferred_key=None):
    keys = ([preferred_key] if preferred_key else []) + CANDIDATE_KEYS
    for k in keys:
        if k and k in info and info[k] is not None:
            return str(info[k])
    # also look for anything that *looks* like a config type key
    for k, v in info.items():
        if v is None:
            continue
        lk = k.lower()
        if "config" in lk and "type" in lk:
            return str(v)
    return "unknown"

def main():
    ap = argparse.ArgumentParser(description="Count snapshots by config_type")
    ap.add_argument("xyz", help="Input .extxyz (trajectory)")
    ap.add_argument("--only", help="Only report count for this type")
    ap.add_argument("--key", default=None, help="Explicit info key to use (default: auto-detect)")
    args = ap.parse_args()

    counts = Counter()
    total = 0

    for atoms in iread(args.xyz, index=":"):
        total += 1
        ctype = get_type(atoms.info, preferred_key=args.key)
        counts[ctype] += 1

    if args.only:
        print(f"{args.only}: {counts.get(args.only, 0)} (of {total} frames)")
        return

    # Print all, sorted by count desc then name
    print(f"Total frames: {total}")
    print("Counts by config_type:")
    for ct, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {ct}: {n}")

if __name__ == "__main__":
    main()

